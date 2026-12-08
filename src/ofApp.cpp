#include "ofApp.h"
#include "ofApp.h"
#include "GLFW/glfw3.h"
#ifdef TARGET_WIN32
#include <commdlg.h>
#pragma comment(lib, "comdlg32.lib")
#endif

// =====================================================================================
// HOW TO ADD AND CALL ISOVISTS (read this first)
// =====================================================================================
// An "isovist" is everything visible from one viewpoint. Here it is measured in 3D by rendering the splat model onto
// the six faces of a cube centred on the viewpoint, then turning every pixel into a hit point.
//
//  1. LOAD the model:            splat.setup("point_cloud.ply");    (in setup(); loads on a background thread)
//     and call splat.update() every frame (in update()); it finishes the load and runs the isovist GPU work.
//  2. WAIT until splat.isLoaded() is true, then once: splat.setupBoundingSphere(); splat.frameModel();
//     (see onModelLoaded() below).
//  3. CALCULATE an isovist from any point:
//         ofxSplatIsos::Isovist iso = splat.computeIsovist(origin);
//     - origin is a glm::vec3 in shader units (= splat units * 300). splat.randomPointOnBoundingSphere() gives one.
//     - rays that hit the model give a model hit (yellow); rays that miss it, or hit beyond the max distance, give a max-distance hit (red).
//     - the result holds the numbers (iso.metrics: volume, radii, hit counts) and the point meshes.
//  4. DRAW it, with the splat camera active:
//         splat.cam.begin();  splat.drawIsovist(iso);  splat.cam.end();
//     What shows
//
// Settings that change the next isovist: splat.setIsovistResolution(), splat.setIsovistMaxDistance(),
// splat.setIsovistPlaneHeight(), splat.minSplatOpacity, splat.buildPointMeshes (false = numbers only, no meshes).
//
// Colours: yellow = hits on the model (large) and on the max distance (small, 50% opacity),
// magenta = model radials, faint white-cyan = max-distance radials (every 10th), cyan = the 2D plane.
// The isovist code itself is in splat_Isos.cpp.
// =====================================================================================

// ---------------------------------------------------------------
// Settings: change these to adjust the app
// ---------------------------------------------------------------
static const char * kModelFile = "point_cloud.ply"; // looked up in bin/data
static const float kAutoIsovistSeconds = 3.f;       // a new isovist at a random origin this often
static const float kMaxDistanceScale = 1.5f;         // isovist max distance, in model radii
static const float kUnits = 300.f;                  // shader units per splat unit (for displayed numbers)
static const float kExportLongSide = 6000.f;        // long side of the exported image, in pixels (limited by the GPU)
static const float kExportDpi = 300.f;              // sets the printed size of the exported PDF page
static int kTitleBarHeight = 72;                    // set in setupGui() from the gui scale
static int kTitleExitWidth = 140;                   // width of the Exit button at the right of the titlebar (also set in setupGui())
static float gGuiScale = 2.f;                       // multiplier on ofxDatGui's default sizes (set in setupGui() so the gui is 1/6 of the window width)
static const ofColor kHoverColor(58, 110, 165);     // soft blue mouse-over highlight, used by the gui and the titlebar
static const char * kAppTitle = ":: Splat_Isovists_App :: v1.0.1 ::";

// radial max slider: exponential mapping of slider position 0..1 to 0.05 .. 100 model radii
static const float kRadialMin = 0.05f;
// unit scale slider (logarithmic): displayed units per splat unit
static const float kUnitMin = 0.01f, kUnitMax = 1000.f;
static float unitFromSlider(float t){ return kUnitMin * std::pow(kUnitMax / kUnitMin, ofClamp(t, 0.f, 1.f)); }
static float unitSliderFromValue(float v){ return std::log(std::max(v, kUnitMin) / kUnitMin) / std::log(kUnitMax / kUnitMin); }
static const float kRadialMax = 100.f;
static float radialScaleFromSlider(float t){ return kRadialMin * std::pow(kRadialMax / kRadialMin, ofClamp(t, 0.f, 1.f)); }
static float radialSliderFromScale(float s){ return std::log(std::max(s, kRadialMin) / kRadialMin) / std::log(kRadialMax / kRadialMin); }

// resolution slider: slider position 0..1 maps to powers of two, 32 .. 1024 per face
static const float kResMinLog2 = 5.f;
static const float kResMaxLog2 = 10.f;
static float resolutionFromSlider(float t){ return std::pow(2.f, kResMinLog2 + (kResMaxLog2 - kResMinLog2) * ofClamp(t, 0.f, 1.f)); }
static float resolutionSliderFromValue(float v){ return (std::log2(std::max(v, 1.f)) - kResMinLog2) / (kResMaxLog2 - kResMinLog2); }
static int snapResolution(float v){ return 1 << (int)std::round(ofClamp(std::log2(std::max(v, 1.f)), kResMinLog2, kResMaxLog2)); }

// ---------------------------------------------------------------
// Setup / update / draw
// ---------------------------------------------------------------

//--------------------------------------------------------------
void ofApp::setup(){
    
#ifdef TARGET_OSX
    ofSetDataPathRoot("../Resources/data/");  //only on for Xcode
#endif
    
	int budge = 500;
	int w = ofGetScreenWidth();
	int h = ofGetScreenHeight();
	w -= budge;
	h -= budge;
	budge /= 2;

	ofSetWindowShape(w, h);
	ofSetWindowPosition(budge, budge);
    
    // step 1: start loading the model (continues in the background; update() finishes it)
    splat.setup(kModelFile);
    ofSetWindowTitle(kAppTitle);
        
    titleLogo.load("icon.png");
    if (titleLogo.isAllocated()) {
        ofPixels iconPix = titleLogo.getPixels();
        iconPix.setImageType(OF_IMAGE_COLOR_ALPHA);
        GLFWimage icon{(int)iconPix.getWidth(), (int)iconPix.getHeight(), iconPix.getData()};
        if (auto * glfwWin = dynamic_cast<ofAppGLFWWindow *>(ofGetWindowPtr())) glfwSetWindowIcon(glfwWin->getGLFWWindow(), 1, &icon);
    }
    
    setupGui();
}

static const float kGuiFontBoost = 1.25f;                // gui text is 25% larger than the row scale alone gives (rows and widths are unchanged)

// default ofxDatGui theme with every size doubled (text, rows, width)
class LargeGuiTheme : public ofxDatGuiTheme {
public:
    LargeGuiTheme(bool rowGaps = true, float scale = gGuiScale, bool magenta = false) : ofxDatGuiTheme(false) {
        const float k = scale;
        color.backgroundOnMouseOver = magenta ? ofColor(110, 30, 100) : kHoverColor; // mouse-over highlight
        if (magenta) color.slider.fill = ofColor(255, 0, 200);
        font.size *= k * kGuiFontBoost;
        stripe.visible = false;
        layout.width *= k;
        layout.height *= k;
        layout.padding *= k;
        layout.vMargin = rowGaps ? layout.vMargin * k : 0.f;
        layout.iconSize *= k;
        layout.labelWidth *= k;
        layout.labelMargin *= k;
        layout.breakHeight *= k;
        layout.textInput.highlightPadding *= k;
        init();
    }
};

//--------------------------------------------------------------
void ofApp::setupGui(){
    {
        // gui width = 1/6 of the window width. ofxDatGui's init() doubles every size again on high-DPI (retina) screens, so allow for that.
        const float dpi = ofxDatGuiIsHighResolution() ? 2.f : 1.f;
        const ofxDatGuiTheme defaults;
        gGuiScale = (ofGetWidth() / 6.f) / (defaults.layout.width * dpi);
        kTitleBarHeight = (int)std::round(defaults.layout.height * gGuiScale * dpi * 72.f / 52.f); // titlebar keeps its proportion to a gui row
        kTitleExitWidth = (int)std::round(defaults.layout.width * gGuiScale * dpi * 140.f / 540.f);
    }
    static LargeGuiTheme largeTheme;
    titleFont = ofxSmartFont::add(largeTheme.font.file, (int)std::round(largeTheme.font.size / kGuiFontBoost * 1.2f)); // the gui's font at 1.2x (title bar text is not boosted)
    static LargeGuiTheme isovistDataTheme(false); // no gaps between the isovistData rows
    gui = std::make_unique<ofxDatGui>(0, kTitleBarHeight); // sits below the titlebar
    gui->setTheme(&largeTheme);
    gui->setAutoDraw(false); // drawn manually in draw(), over a black backing rectangle
    auto spacer = [&](){ gui->addBreak()->setHeight(largeTheme.layout.height); };

    tgRadials = gui->addToggle("Show radials", splat.showRadials);
    tgModelHits = gui->addToggle("Show model hits", splat.showModelHits);
    tgMaxHits = gui->addToggle("Show max-distance hits", splat.showMaxHits);
    tgPlane = gui->addToggle("Show 2D plane isovist", splat.showPlaneIsovist);
    tgAxes = gui->addToggle("Show XYZ axes", showAxes);
    tgGrid = gui->addToggle("Show XY grid", splat.showGrid);
    tgAll = gui->addToggle("Show all", true);
    tgSamplePlane = gui->addToggle("Show sample plane", splat.showSamplePlane);
    btnSampling = gui->addButton("");
    btnSampling->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    btnPlacement = gui->addButton(""); // origin choice: timed random or user defined (only shown in sample plane mode)
    btnPlacement->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    btnPlaneAxis = gui->addButton("");
    btnPlaneAxis->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    spacer();

    slMaxDist = gui->addSlider("Radial max.", kRadialMin, kRadialMax, kMaxDistanceScale);
    slMaxDist->setPrecision(2);
    slMaxDist->setValueMapping(radialScaleFromSlider, radialSliderFromScale);
    slResolution = gui->addSlider("Resolution", 32, 1024, 256); // per cube face, powers of two
    slResolution->setPrecision(0);
    slResolution->setValueMapping(resolutionFromSlider, resolutionSliderFromValue);
    slVisible = gui->addSlider("Isovists seen", 0, maxIsovists, visibleIsovists);
    slVisible->setPrecision(0);
    slPlaneHeight = gui->addSlider("2D isovist Z", 0.f, 1.f, 0.5f);
    slUserA = gui->addSlider("Origin X", 0.f, 1.f, 0.5f); // user mode only: position across the model bounds (labels follow the plane axes)
    slUserA->setPrecision(2);
    slUserB = gui->addSlider("Origin Y", 0.f, 1.f, 0.5f);
    slUserB->setPrecision(2);
    slSamplePlaneZ = gui->addSlider("Origin Z", -1.f, 1.f, 0.f); // origin (sample) plane height, independent of and parallel to the 2D isovist plane
    spacer();

    auto * isovistData = gui->addFolder("ISOVIST DATA", ofColor::white);
    lblFps = isovistData->addLabel("");
    lblPoints = isovistData->addLabel("");
    lblTime = isovistData->addLabel("");
    lblOrigin = isovistData->addLabel("");
    lblVolume = isovistData->addLabel("");
    lblRadMean = isovistData->addLabel("");
    lblModelHits = isovistData->addLabel("");
    lblMaxHits = isovistData->addLabel("");
    isovistData->setTheme(&isovistDataTheme);
    isovistData->collapse();
    spacer();

    gui->addButton("Load new splat scene")->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    gui->addButton("Re-crop")->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    gui->addButton("Reframe camera")->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    gui->addButton("Export image")->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    btnFullscreen = gui->addButton("Display Fullscreen");
    btnFullscreen->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    btnExit = gui->addButton("Exit");
    btnExit->setLabelAlignment(ofxDatGuiAlignment::CENTER);

    // import region panel (replaces the main gui while a file is being imported). It is compact and split into two
    // columns - controls on the left, crop sliders on the right - so it fits inside the window height.
    static LargeGuiTheme importTheme(true, gGuiScale, true); // same size as the main gui, magenta sliders
    const float importGap = largeTheme.layout.height;
    importGui = std::make_unique<ofxDatGui>(0, kTitleBarHeight);
    importGui->setTheme(&importTheme);
    importGui->setAutoDraw(false);
    importGui->addLabel("CHOOSE IMPORT REGION");
    lblImport = importGui->addLabel("scanning...");
    importGui->addBreak()->setHeight(importGap);
    auto * axisFolder = importGui->addFolder("AXIS CONTROL", ofColor::white);
    for (const char * label : { "Swap X <-> Y", "Swap Y <-> Z", "Swap X <-> Z", "Flip X", "Flip Y", "Flip Z" }) {
        axisFolder->addButton(label)->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    }
    importGui->addBreak()->setHeight(importGap);
    auto * cropFolder = importGui->addFolder("MODEL CROPPING", ofColor::white);
    slTrim = cropFolder->addSlider("Trim all axes", 0.f, 49.f, 0.f);
    slTrim->setPrecision(1);
    slUnit = cropFolder->addSlider("Unit scale", kUnitMin, kUnitMax, 1.f); // displayed units per splat unit; sets the grid spacing
    slUnit->setPrecision(3);
    slUnit->setValueMapping(unitFromSlider, unitSliderFromValue);
    const char * axisName[3] = { "X", "Y", "Z" };
    for (int a = 0; a < 3; a++) {
        slLo[a] = cropFolder->addSlider("Min " + std::string(axisName[a]) + " %", 0.f, 100.f, 0.f);
        slHi[a] = cropFolder->addSlider("Max " + std::string(axisName[a]) + " %", 0.f, 100.f, 100.f);
        slLo[a]->setPrecision(1);
        slHi[a]->setPrecision(1);
    }
    importGui->addBreak()->setHeight(importGap);
    importGui->addButton("Continue to analysis")->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    importGui->addButton("Cancel")->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    importGui->addButton("Reframe camera")->setLabelAlignment(ofxDatGuiAlignment::CENTER);
    importGui->onButtonEvent(this, &ofApp::onImportButton);
    importGui->onSliderEvent(this, &ofApp::onImportSlider);
    importGui->setVisible(false);
    gui->focus();
    lastWindowed = !(ofGetWindowMode() == OF_WINDOW); // force updateWindowMode() to apply the current mode
    updateWindowMode();

    gui->onButtonEvent(this, &ofApp::onButton);
    gui->onToggleEvent(this, &ofApp::onToggle);
    gui->onSliderEvent(this, &ofApp::onSlider);
}

//--------------------------------------------------------------
void ofApp::onButton(ofxDatGuiButtonEvent e){
    const std::string l = e.target->getLabel();
    if (l == "Exit") { ofGetWindowPtr()->setWindowShouldClose(); return; }
    if (l == "Load new splat scene") { loadModelFromDialog(); return; }
    if (l == "Re-crop") { if (modelReady && !splat.getModelPath().empty()) startImport(splat.getModelPath(), true); return; }
    if (e.target == btnFullscreen) { toggleFullscreen(); return; }
    if (e.target == btnPlacement) {
        userPlacement = !userPlacement;
        if (userPlacement) splat.showSamplePlane = true; // helpful starting point for placing; the toggle can still switch it off
        userDropped = false;                      // user mode starts with the isovist following the cursor
        userPlaceRequested = false;
        if (!userPlacement) lastIsovistTime = ofGetElapsedTimef(); // back to timed random: restart the interval from now
        return;
    }
    if (e.target == btnSampling) { samplingMode = (samplingMode + 1) % 3; if (modelReady) resampleRequested = true; return; }
    if (e.target == btnPlaneAxis) { splat.isovistUpAxis = splat.isovistUpAxis == 2 ? 0 : splat.isovistUpAxis + 1; if (modelReady) { centreSamplePlane(); resampleRequested = true; } return; } // XY -> YZ -> XZ
    if (!modelReady) return;
    if (l == "Reframe camera") splat.frameModel();
    else if (l == "Export image") exportRequested = true; // done at the end of draw()
}

//--------------------------------------------------------------
void ofApp::onToggle(ofxDatGuiToggleEvent e){
    if (e.target == tgRadials) splat.showRadials = e.checked;
    else if (e.target == tgModelHits) splat.showModelHits = e.checked;
    else if (e.target == tgMaxHits) splat.showMaxHits = e.checked;
    else if (e.target == tgPlane) splat.showPlaneIsovist = e.checked;
    else if (e.target == tgAxes) showAxes = e.checked;
    else if (e.target == tgGrid) splat.showGrid = e.checked;
    else if (e.target == tgAll) setAllDisplays(e.checked);
    else if (e.target == tgSamplePlane) splat.showSamplePlane = e.checked;
}

//--------------------------------------------------------------
void ofApp::onSlider(ofxDatGuiSliderEvent e){
    if (e.target == slSamplePlaneZ) { splat.samplePlaneZ = e.value; if (modelReady && samplingMode == 2) resampleRequested = true; return; }
    if (!modelReady) return;
    if (e.target == slUserA || e.target == slUserB) {   // sliders place the origin directly and drop the isovist there
        userA = (float)slUserA->getValue();
        userB = (float)slUserB->getValue();
        userDropped = true;
        userPlaceRequested = true;
        return;
    }
    if (e.target == slPlaneHeight) splat.setIsovistPlaneHeight(e.value);
    else if (e.target == slMaxDist) splat.setIsovistMaxDistance(e.value);
    else if (e.target == slResolution) {
        const int res = snapResolution(e.value);
        if (res != splat.getIsovistResolution()) splat.setIsovistResolution(res);
    }
    else if (e.target == slVisible) setVisibleIsovists((int)std::round(e.value));
}

//--------------------------------------------------------------
// refresh readouts and keep controls in sync with the app state (e.g. after key presses)
void ofApp::updateGui(){
    const float s = kUnits / splat.unitScale; // shader units per displayed unit
    lblFps->setLabel("FPS: " + ofToString(ofGetFrameRate(), 1));
    lblTime->setLabel("Isovist calc time: " + ofToString(isovistMs, 1) + " ms");
    {
        std::string n = std::to_string(splat.getNumSplats());
        for (int i = (int)n.size() - 3; i > 0; i -= 3) n.insert(i, ",");
        lblPoints->setLabel("splat points: " + n);
    }
    {
        static const char * modes[3] = { "Sampling: on sphere surface", "Sampling: in upper sphere volume", "Sampling: from plane" };
        btnSampling->setLabel(modes[samplingMode]);
    }
    {
        static const char * planes[3] = { "2D Isovist plane axes: YZ", "2D Isovist plane axes: XZ", "2D Isovist plane axes: XY" }; // indexed by the axis perpendicular to the plane
        static const char * axes[3] = { "X", "Y", "Z" };
        btnPlaneAxis->setLabel(planes[splat.isovistUpAxis]);
        slPlaneHeight->setLabel(std::string("2D isovist ") + axes[splat.isovistUpAxis]);
    }
    if (isovists.empty()) {
        lblOrigin->setLabel("origin: (none yet)");
        lblVolume->setLabel("volume: -");
        lblRadMean->setLabel("Radial Min: - Max: - Mean: -");
        lblModelHits->setLabel("model hits: -");
        lblMaxHits->setLabel("max hits: -");
    } else {
        const auto & iso = isovists.back();
        const auto & m = iso.metrics;
        lblOrigin->setLabel("origin: " + ofToString(iso.origin / s, 2));
        lblVolume->setLabel("volume: " + ofToString(m.volume / (s * s * s), 3));
        lblRadMean->setLabel("Radial Min: " + ofToString(m.minRadius / s, 3) + " Max: " + ofToString(m.maxRadius / s, 3) + " Mean: " + ofToString(m.meanRadius / s, 3));
        lblModelHits->setLabel("model hits: " + ofToString(m.modelHits));
        lblMaxHits->setLabel("max hits: " + ofToString(m.maxHits));
    }
    slResolution->setValue(splat.getIsovistResolution());

    tgRadials->setChecked(splat.showRadials);
    tgModelHits->setChecked(splat.showModelHits);
    tgMaxHits->setChecked(splat.showMaxHits);
    tgPlane->setChecked(splat.showPlaneIsovist);
    tgAxes->setChecked(showAxes);
    tgGrid->setChecked(splat.showGrid);
    {
        static int shownForMode = -1, shownForUser = -1;
        const int user = userMode() ? 1 : 0;
        if (shownForMode != samplingMode || shownForUser != user) {
            shownForMode = samplingMode;
            shownForUser = user;
            tgSamplePlane->setVisible(samplingMode == 2);
            slSamplePlaneZ->setVisible(samplingMode == 2);
            btnPlacement->setVisible(samplingMode == 2);
            slUserA->setVisible(user != 0);           // the placement controls only exist while the user chooses the origin
            slUserB->setVisible(user != 0);
            slSamplePlaneZ->setValue(splat.samplePlaneZ);
            gui->layoutGui();
        }
    }
    {
        static const char * axes[3] = { "X", "Y", "Z" };
        const int ua = splat.isovistUpAxis;
        slUserA->setLabel(std::string("Origin ") + axes[(ua + 1) % 3]);
        slUserB->setLabel(std::string("Origin ") + axes[(ua + 2) % 3]);
        btnPlacement->setLabel(userPlacement ? "Origins: user defined" : "Origins: timed random");
    }
    tgSamplePlane->setChecked(splat.showSamplePlane);
    btnFullscreen->setLabel(ofGetWindowMode() == OF_FULLSCREEN ? "Display in window" : "Display Fullscreen");
    tgAll->setChecked(splat.showRadials && splat.showModelHits && splat.showMaxHits && splat.showPlaneIsovist);
    slPlaneHeight->setValue(splat.getIsovistPlaneHeight());
    slMaxDist->setValue(splat.maxDistanceScale);
    slVisible->setValue(visibleIsovists);
}

//--------------------------------------------------------------
// drops every isovist and anything still queued for them
void ofApp::clearIsovists(){
    isovists.clear();
    isovistPending = false;
    isovistMs = 0.f;
}

//--------------------------------------------------------------
// asks for a .ply in the file manager, then restarts the load. splat.load() finishes or cancels any running isovist
// and isovist work first, so nothing
void ofApp::loadModelFromDialog(){
    if (splat.isLoading()) return; // a load is already running
    const ofFileDialogResult res = ofSystemLoadDialog("Choose a .ply splat model", false, ofToDataPath("", true));
    if (!res.bSuccess) return;
    if (ofToLower(ofFilePath::getFileExt(res.filePath)) != "ply") {
        loadMessage = "Please choose a .ply file";
        return;
    }
    startImport(res.filePath); // step one of the import: scan the file and choose the region (see onImportButton)
}

//--------------------------------------------------------------
// step 2: runs once, the first frame after the model has finished loading
void ofApp::onModelLoaded(){
    splat.setupBoundingSphere(1.f);                   // sampling sphere size, in model radii
    centreSamplePlane();                              // sample plane starts at half the model's height along the up axis
    splat.setIsovistMaxDistance(kMaxDistanceScale);
    splat.frameModel();                               // point the camera at the whole model
    lastIsovistTime = ofGetElapsedTimef() + 1.f - kAutoIsovistSeconds; // the first isovist starts 1 s from now, via the auto timer in update()
    modelReady = true;
    modelEverReady = true;
}

//--------------------------------------------------------------
// import step 1: scan the file (the current model, if any, stays loaded and is restored on Cancel)
void ofApp::startImport(const std::string & path, bool keepAxes){
    if (splat.isLoading() || importing) return;
    loadMessage.clear();
    importing = true;
    importSynced = false;
    importGui->setVisible(true);
    importGui->focus();
    gui->setVisible(false);
    splat.setImportViewInset((float)importGui->getWidth());
    splat.beginImport(path, keepAxes);
}

//--------------------------------------------------------------
void ofApp::endImport(){
    importing = false;
    importSynced = false;
    splat.cancelImport();
    importGui->setVisible(false);
    gui->setVisible(true);
    gui->focus();
    if (modelReady) splat.frameModel(); // the preview moved the camera
}

//--------------------------------------------------------------
// the scan has finished: show the automatic starting box on the sliders
void ofApp::syncImportGui(){
    importSynced = true;
    for (int a = 0; a < 3; a++) {
        slLo[a]->setValue(splat.getImportLo(a), false);
        slHi[a]->setValue(splat.getImportHi(a), false);
    }
    slTrim->setValue(0.f, false);
}

//--------------------------------------------------------------
void ofApp::onImportSlider(ofxDatGuiSliderEvent e){
    if (e.target == slUnit) { splat.unitScale = slUnit->getValue(); return; }
    if (!splat.isImportReady()) return;
    if (e.target == slTrim) {
        splat.setImportTrim(slTrim->getValue());
        for (int a = 0; a < 3; a++) {
            slLo[a]->setValue(splat.getImportLo(a), false);
            slHi[a]->setValue(splat.getImportHi(a), false);
        }
        return;
    }
    for (int a = 0; a < 3; a++) {
        if (e.target == slLo[a] || e.target == slHi[a]) {            float lo = slLo[a]->getValue(), hi = slHi[a]->getValue();
            if (e.target == slLo[a] && lo > hi) { hi = lo; slHi[a]->setValue(hi, false); }
            if (e.target == slHi[a] && hi < lo) { lo = hi; slLo[a]->setValue(lo, false); }
            splat.setImportRange(a, lo, hi);
        }
    }
}

//--------------------------------------------------------------
// import step 2: "Import" loads only the splats inside the box; "Cancel" keeps what was loaded before
void ofApp::onImportButton(ofxDatGuiButtonEvent e){
    {
        const std::string lab = e.target->getLabel();
        bool changed = true;
        if (lab == "Swap X <-> Y") splat.swapImportAxes(0, 1);
        else if (lab == "Swap Y <-> Z") splat.swapImportAxes(1, 2);
        else if (lab == "Swap X <-> Z") splat.swapImportAxes(0, 2);
        else if (lab == "Flip X") splat.flipImportAxis(0);
        else if (lab == "Flip Y") splat.flipImportAxis(1);
        else if (lab == "Flip Z") splat.flipImportAxis(2);
        else changed = false;
        if (changed) { syncImportGui(); return; }
    }
    const std::string l = e.target->getLabel();
    if (l == "Cancel") { endImport(); return; }
    if (l == "Reframe camera") { splat.reframeImportView(true); return; }
    if (l != "Continue to analysis" || !splat.isImportReady() || splat.getImportKept() == 0) return;
    importing = false;
    importSynced = false;
    importGui->setVisible(false);
    gui->setVisible(true);
    gui->focus();
    modelReady = false;
    clearIsovists();
    splat.applyImport();
}

//--------------------------------------------------------------
void ofApp::drawImport(){
    if (!splat.isImportReady()) {
        drawLoading();
    } else {
        ofBackground(0);
        splat.cam.begin();
        splat.drawImportPreview();
        splat.cam.end();
        std::string n = std::to_string(splat.getImportKept());
        for (int i = (int)n.size() - 3; i > 0; i -= 3) n.insert(i, ",");
        std::string t = std::to_string(splat.getImportTotal());
        for (int i = (int)t.size() - 3; i > 0; i -= 3) t.insert(i, ",");
        lblImport->setLabel("keeping ~" + n + " of " + t);
    }
    importGui->draw();
    drawTitleBar();
}

//--------------------------------------------------------------
void ofApp::update(){
    splat.update(); // must be called every frame: finishes loading and runs isovist GPU work
    const bool guiHidden = !modelEverReady && splat.isLoading(); // first start up: no gui until the model has loaded
    if (!guiHidden) gui->update();  // needed because the gui's auto-draw (and auto-update) is off
    updateWindowMode();

    if (importing) {
        importGui->update();
        if (splat.hasImportFailed()) {
            loadMessage = splat.getImportError();
            ofSetClipboardString(loadMessage);
            endImport();
        } else if (splat.isImportReady() && !importSynced) syncImportGui();
        return;
    }

    if (!modelReady) {
        if (splat.hasLoadFailed()) {
            loadMessage = splat.getLoadError();
            ofSetClipboardString(loadMessage);
            splat.unload(); // release the partial model; the old one is already gone
        } else if (splat.isLoaded()) onModelLoaded();
        return;
    }

    collectFinishedIsovist(); // pick up a finished isovist
    if (resampleRequested && !isovistPending) {        resampleRequested = false;
        replaceNext = true;
        lastIsovistTime = ofGetElapsedTimef();
        addRandomIsovist();
    }
    updateGui();
    updateUserPlacement();

    // start a new isovist at a random origin every few seconds (skipped while one is still being calculated, or in user mode)
    if (!autoIsovistPaused && !userMode() && !isovistPending && ofGetElapsedTimef() - lastIsovistTime >= kAutoIsovistSeconds) {
        lastIsovistTime = ofGetElapsedTimef();
        addRandomIsovist();
    }
}

//--------------------------------------------------------------
void ofApp::draw(){
    if (importing) { drawImport(); return; }
    if (!modelReady) {
        drawLoading();
        if (!(!modelEverReady && splat.isLoading())) {  // gui hidden during the first load
            drawGuiBackground();
            gui->draw(); // keeps "Load Splats" reachable after a failed load or while a later model loads
        }
        drawTitleBar();
        return;
    }
    drawScene();
    drawGuiBackground();
    gui->draw();
    drawTitleBar();
    if (exportRequested) exportViewPdf();
}

//--------------------------------------------------------------
// the 3D view without any gui; shared by the live draw and the image export
void ofApp::drawScene(){
    splat.draw();       // the splat model (it also clears the screen)
    drawGrid();         // under the isovists
    splat.cam.begin();
    if (samplingMode == 2) splat.drawSamplePlane(); // follows the "Show sample plane" toggle, also in user mode
    splat.cam.end();
    drawIsovists();     // isovists are drawn on top of the model
    drawAxes();
}

//--------------------------------------------------------------
// writes a one-page PDF whose page is the given JPEG image (full resolution, no re-encoding)
static bool writeImagePdf(const std::string & path, const ofBuffer & jpg, int w, int h, float dpi){
    const float pw = w * 72.f / dpi, ph = h * 72.f / dpi;
    char b[256];
    std::string out = "%PDF-1.4\n";
    std::vector<size_t> off;
    auto begin = [&](){ off.push_back(out.size()); };
    begin(); out += "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n";
    begin(); out += "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n";
    begin();
    snprintf(b, sizeof(b), "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n", pw, ph);
    out += b;
    begin();
    snprintf(b, sizeof(b), "4 0 obj\n<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length %zu >>\nstream\n", w, h, (size_t)jpg.size());
    out += b;
    out.append(jpg.getData(), jpg.size());
    out += "\nendstream\nendobj\n";
    snprintf(b, sizeof(b), "q %.2f 0 0 %.2f 0 0 cm /Im0 Do Q\n", pw, ph);
    const std::string content = b;
    begin();
    snprintf(b, sizeof(b), "5 0 obj\n<< /Length %zu >>\nstream\n", content.size());
    out += b;
    out += content;
    out += "endstream\nendobj\n";
    const size_t xref = out.size();
    out += "xref\n0 6\n0000000000 65535 f \n";
    for (size_t o : off) { snprintf(b, sizeof(b), "%010zu 00000 n \n", o); out += b; }
    snprintf(b, sizeof(b), "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%zu\n%%%%EOF\n", xref);
    out += b;
    return ofBufferToFile(path, ofBuffer(out.data(), out.size()), true);
}

//--------------------------------------------------------------
// renders the live 3D view (no gui, no titlebar) offscreen at high resolution and saves it as a PDF
void ofApp::exportViewPdf(){
    exportRequested = false;
    draggingTitleBar = false;
    splat.cam.enableMouseInput();
    std::string path;
    // default name: <model name>_<yyyymmdd_hhmmss>.pdf
    std::string modelName = ofFilePath::getBaseName(splat.getModelPath());
    if (modelName.empty()) modelName = "isovist_view";
    for (char & ch : modelName) if (std::string("<>:\"/\\|?*").find(ch) != std::string::npos) ch = '_';
    const std::string defaultName = modelName + "_" + ofGetTimestampString("%Y%m%d_%H%M%S") + ".pdf";
#ifdef TARGET_WIN32
    {
        // ofSystemSaveDialog() calls SetWindowPos(..., 0, 0, ...) without SWP_NOMOVE, which throws the window to the screen corner,
        // so the standard Windows save dialog is used directly.
        wchar_t fileName[MAX_PATH] = { 0 };
        MultiByteToWideChar(CP_UTF8, 0, defaultName.c_str(), -1, fileName, MAX_PATH);
        OPENFILENAMEW ofn;
        memset(&ofn, 0, sizeof(ofn));
        ofn.lStructSize = sizeof(ofn);
        ofn.hwndOwner = ofGetWin32Window();
        ofn.lpstrFilter = L"PDF (*.pdf)\0*.pdf\0";
        ofn.lpstrFile = fileName;
        ofn.nMaxFile = MAX_PATH;
        ofn.lpstrDefExt = L"pdf";
        ofn.lpstrTitle = L"Export view as PDF";
        ofn.Flags = OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_OVERWRITEPROMPT | OFN_HIDEREADONLY | OFN_NOCHANGEDIR;
        if (!GetSaveFileNameW(&ofn)) return;
        char narrow[MAX_PATH * 4] = { 0 };
        WideCharToMultiByte(CP_UTF8, 0, fileName, -1, narrow, (int)sizeof(narrow), nullptr, nullptr);
        path = narrow;
    }
#else
    ofFileDialogResult res = ofSystemSaveDialog(defaultName, "pdf", "Export view as PDF");
    if (!res.bSuccess) return;
    path = res.getPath();
#endif
    const std::string lower = ofToLower(path);
    if (lower.size() >= 4 && lower.compare(lower.size() - 4, 4, ".pdf") == 0) { /* already ends in .pdf */ }
    else if (lower.size() >= 3 && lower.compare(lower.size() - 3, 3, "pdf") == 0) path.insert(path.size() - 3, "."); // dialog appended "pdf" without a dot
    else path += ".pdf";

    GLint maxRb = 0, maxTex = 0;
    glGetIntegerv(GL_MAX_RENDERBUFFER_SIZE, &maxRb);
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTex);
    const float winW = (float)ofGetWidth(), winH = (float)ofGetHeight();
    const float target = std::min(kExportLongSide, (float)std::min(maxRb, maxTex));
    const float scale = target / std::max(winW, winH);
    const int w = std::max(1, (int)std::round(winW * scale));
    const int h = std::max(1, (int)std::round(winH * scale));

    ofFbo fbo;
    ofFbo::Settings fs;
    fs.width = w;
    fs.height = h;
    fs.internalformat = GL_RGBA8;
    fs.useDepth = true;
    fs.textureTarget = GL_TEXTURE_2D;
    fs.numSamples = 4;
    fbo.allocate(fs);
    if (!fbo.isAllocated()) { fs.numSamples = 0; fbo.allocate(fs); }
    if (!fbo.isAllocated()) { ofLogError("export") << "could not allocate a " << w << "x" << h << " render target"; return; }

    splat.renderScale = scale; // point sizes and line widths grow with the image
    splat.syncSort = true;     // the exported image must use an exact, current depth order
    fbo.begin(OF_FBOMODE_NODEFAULTS); // no Y flip of oF's own drawing, so it matches the splat shader (which never flips)
    ofClear(0, 0, 0, 255);
    drawScene();
    fbo.end();
    splat.syncSort = false;
    splat.renderScale = 1.f;

    ofPixels pix;
    fbo.readToPixels(pix);
    pix.setImageType(OF_IMAGE_COLOR);
    pix.mirror(true, false); // the framebuffer is read bottom-up; flip it so the PDF is upright
    ofBuffer jpg;
    ofSaveImage(pix, jpg, OF_IMAGE_FORMAT_JPEG, OF_IMAGE_QUALITY_BEST);
    if (writeImagePdf(path, jpg, w, h, kExportDpi)) ofLogNotice("export") << "saved " << path << " (" << w << "x" << h << " px)";
    else ofLogError("export") << "could not write " << path;
}

//--------------------------------------------------------------
// openFrameworks restores a framed, resized window when leaving fullscreen on Windows. The window here is borderless,
// so remember its rectangle and put the borderless style and exact size back afterwards.
void ofApp::toggleFullscreen(){
    if (ofGetWindowMode() == OF_WINDOW) {
        windowedRect = ofRectangle(ofGetWindowPositionX(), ofGetWindowPositionY(), ofGetWidth(), ofGetHeight());
        ofSetFullscreen(true);
        return;
    }
    ofSetFullscreen(false);
#ifdef TARGET_WIN32
    HWND hwnd = ofGetWin32Window();
    SetWindowLong(hwnd, GWL_EXSTYLE, 0);
    SetWindowLong(hwnd, GWL_STYLE, WS_POPUP | WS_VISIBLE | WS_CLIPCHILDREN | WS_CLIPSIBLINGS);
    SetWindowPos(hwnd, HWND_NOTOPMOST, (int)windowedRect.x, (int)windowedRect.y, (int)windowedRect.width, (int)windowedRect.height,
                 SWP_FRAMECHANGED | SWP_SHOWWINDOW);
#else
    ofSetWindowShape(windowedRect.width, windowedRect.height);
    ofSetWindowPosition(windowedRect.x, windowedRect.y);
#endif
}

//--------------------------------------------------------------
// the titlebar (and its Exit button) only exist in window mode; in fullscreen the gui moves to the top
// and its own Exit button is shown instead
void ofApp::updateWindowMode(){
    const bool windowed = ofGetWindowMode() == OF_WINDOW;
    if (windowed == lastWindowed) return;
    lastWindowed = windowed;
    gui->setPosition(0, windowed ? kTitleBarHeight : 0);
    importGui->setPosition(0, windowed ? kTitleBarHeight : 0);
    btnExit->setVisible(!windowed);
    gui->layoutGui();
    importGui->layoutGui();
}

//--------------------------------------------------------------
static ofRectangle titleExitRect(){
    return ofRectangle(ofGetWidth() - kTitleExitWidth, 0, kTitleExitWidth, kTitleBarHeight);
}

//--------------------------------------------------------------
// the app's own titlebar (the window is borderless): centred title, Exit button, drag to move the window
void ofApp::drawTitleBar(){
    if (ofGetWindowMode() != OF_WINDOW) return;
    ofPushStyle();
    ofDisableDepthTest();
    ofSetColor(26);
    ofFill();
    ofDrawRectangle(0, 0, ofGetWidth(), kTitleBarHeight);
    ofSetColor(60);
    ofDrawLine(0, kTitleBarHeight, ofGetWidth(), kTitleBarHeight);

    const ofRectangle ex = titleExitRect();
    ofSetColor(ex.inside(ofGetMouseX(), ofGetMouseY()) ? kHoverColor : ofColor(26));
    ofDrawRectangle(ex);

    if (titleLogo.isAllocated()) {
        const float logoSize = kTitleBarHeight * 0.6f;
        const float pad = (kTitleBarHeight - logoSize) * 0.5f;
        ofSetColor(255);
        titleLogo.draw(pad, pad, logoSize, logoSize);
    }

    ofSetColor(238);
    const std::string title = ofToUpper(kAppTitle);
    const ofRectangle r = titleFont->rect(title);
    titleFont->draw(title, (int)(ofGetWidth() * 0.5f - r.width * 0.5f - r.x), (int)(kTitleBarHeight * 0.5f + r.height * 0.5f));
    const ofRectangle er = titleFont->rect("EXIT");
    titleFont->draw("EXIT", (int)(ex.x + ex.width * 0.5f - er.width * 0.5f - er.x), (int)(kTitleBarHeight * 0.5f + er.height * 0.5f));
    ofPopStyle();
}

//--------------------------------------------------------------
void ofApp::mousePressed(int x, int y, int button){
    if (button == 0) { clickStart = {x, y}; clickDown = true; } // may become a click (see mouseReleased)
    if (button != 0 || ofGetWindowMode() != OF_WINDOW || y >= kTitleBarHeight) return;
    if (titleExitRect().inside(x, y)) {
        ofGetWindowPtr()->setWindowShouldClose();
        return;
    }
    draggingTitleBar = true;
    titleDragStart = {x, y};
    splat.cam.disableMouseInput(); // don't orbit the camera while moving the window
}

//--------------------------------------------------------------
void ofApp::mouseDragged(int x, int y, int button){
    if (draggingTitleBar) {
        ofSetWindowPosition(ofGetWindowPositionX() + x - titleDragStart.x, ofGetWindowPositionY() + y - titleDragStart.y);
    }
}

//--------------------------------------------------------------
void ofApp::mouseReleased(int x, int y, int button){
    if (draggingTitleBar) {
        draggingTitleBar = false;
        splat.cam.enableMouseInput();
    }
    if (button == 0 && clickDown) {
        clickDown = false;
        // a click is a press and release within a few pixels, so orbiting the camera never counts
        const bool isClick = glm::distance(glm::vec2(x, y), glm::vec2(clickStart)) < 5.f;
        if (isClick && modelReady && !importing && userMode() && cursorOverScene(x, y) && cursorOverScene(clickStart.x, clickStart.y)) {
            if (userDropped) {
                userDropped = false;          // pick the isovist up again: it follows the cursor
            } else {
                float fa, fb;                 // drop it exactly where the click landed
                if (splat.samplePlaneFromScreen((float)x, (float)y, fa, fb)) { userA = fa; userB = fb; }
                userDropped = true;
                userPlaceRequested = true;
            }
        }
    }
}

//--------------------------------------------------------------
// black backing behind the gui so nothing shows through the joins between components
void ofApp::drawGuiBackground(){
    ofPushStyle();
    ofSetColor(0);
    ofFill();
    ofDrawRectangle(gui->getPosition().x, gui->getPosition().y, gui->getWidth(), gui->getHeight());
    ofPopStyle();
}

// ---------------------------------------------------------------
// Isovists
// ---------------------------------------------------------------

//--------------------------------------------------------------
// steps 3 and 4: start calculating one isovist from `origin`. It runs on a worker thread, so the view keeps updating;
// collectFinishedIsovist() picks the result up a few frames later. Only one runs at a time: if one is still busy this is skipped.
// Copy this function to calculate isovists from your own origins (any glm::vec3 inside the model, in shader units).
void ofApp::addIsovist(glm::vec3 origin){
    if (!splat.isLoaded()) return;
    if (splat.requestIsovist(origin)) isovistPending = true;
}

//--------------------------------------------------------------
// step 3, every frame: take a finished isovist (if any), keep it, and queue its plane and radials.
void ofApp::collectFinishedIsovist(){
    ofxSplatIsos::Isovist iso;
    if (!splat.popIsovist(iso)) return;
    isovistPending = false;
    const auto & t = iso.timings;
    isovistMs = t.sortMs + t.cullMs + t.gpuMs + t.readbackMs + t.pixelMs + t.mergeMs; // the calculation stages only
    if (replaceNext) { replaceNext = false; if (!isovists.empty()) isovists.pop_back(); }
    isovists.push_back(std::move(iso));

    // keep only the newest few isovists
    while ((int)isovists.size() > maxIsovists) isovists.pop_front();
}

//--------------------------------------------------------------
// a random origin on the sampling sphere around the model, or anywhere inside its volume
void ofApp::addRandomIsovist(){
    if (userMode()) { addIsovist(splat.samplePlanePoint(userA, userB)); return; } // user mode: the origin is the user's choice, never random
    addIsovist(samplingMode == 0 ? splat.randomPointOnBoundingSphere()
             : samplingMode == 1 ? splat.randomPointInBoundingSphere()
                                 : splat.randomPointOnSamplePlane());
}

//--------------------------------------------------------------
// user mode: put the origin at (fa, fb) across the model bounds on the sample plane; replaces the newest isovist
void ofApp::placeUserIsovist(float fa, float fb){
    userA = fa;
    userB = fb;
    slUserA->setValue(fa, false); // false: update the sliders without triggering another placement
    slUserB->setValue(fb, false);
    addIsovist(splat.samplePlanePoint(fa, fb));
    if (isovistPending) replaceNext = true;
}

//--------------------------------------------------------------
bool ofApp::cursorOverScene(int x, int y) const {
    if (x < 0 || y < 0 || x >= ofGetWidth() || y >= ofGetHeight()) return false;
    if (ofGetWindowMode() == OF_WINDOW && y < kTitleBarHeight) return false;
    const ofRectangle g(gui->getPosition().x, gui->getPosition().y, gui->getWidth(), gui->getHeight());
    return !g.inside(x, y);
}

//--------------------------------------------------------------
// every frame in user mode: a pending click / slider placement goes first; otherwise, while the isovist is not dropped,
// it follows the cursor over the sample plane. One isovist runs at a time, so the follow simply catches up when the cursor stops.
void ofApp::updateUserPlacement(){
    if (!userMode() || importing || isovistPending) return;
    if (userPlaceRequested) {
        userPlaceRequested = false;
        placeUserIsovist(userA, userB);
        return;
    }
    if (userDropped || ofGetMousePressed(0)) return; // dropped, or the camera is being orbited
    const int mx = ofGetMouseX(), my = ofGetMouseY();
    static int lastMx = -1, lastMy = -1;
    if (mx == lastMx && my == lastMy) return; // only a real cursor movement moves the origin (not zoom / orbit under a still cursor)
    lastMx = mx; lastMy = my;
    if (!cursorOverScene(mx, my)) return;
    float fa, fb;
    if (!splat.samplePlaneFromScreen((float)mx, (float)my, fa, fb)) return; // edge-on view: no usable hit
    if (std::fabs(fa - userA) < 0.002f && std::fabs(fb - userB) < 0.002f) return; // cursor has not moved enough to matter
    placeUserIsovist(fa, fb);
}

//--------------------------------------------------------------
// plane height = middle of the model along the current up axis (as a fraction of the sampling sphere radius)
void ofApp::centreSamplePlane(){
    if (splat.boundingRadius <= 0.f) return;
    const int ua = splat.isovistUpAxis;
    splat.samplePlaneZ = ofClamp(0.5f * (splat.modelMin[ua] + splat.modelMax[ua]) / splat.boundingRadius, -1.f, 1.f);
    slSamplePlaneZ->setValue(splat.samplePlaneZ, false);
}

//--------------------------------------------------------------
// how many of the kept isovists are drawn (the newest ones)
void ofApp::setVisibleIsovists(int n){
    visibleIsovists = std::max(0, std::min(n, maxIsovists));
}

//--------------------------------------------------------------
// switch every isovist layer on or off together
void ofApp::setAllDisplays(bool on){
    splat.showRadials = on;
    splat.showModelHits = on;
    splat.showMaxHits = on;
    splat.showPlaneIsovist = on;
}

// ---------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------

//--------------------------------------------------------------
// step 5: draw the newest `visibleIsovists` isovists
void ofApp::drawIsovists(){
    if (isovists.empty() || visibleIsovists <= 0) return;
    const size_t first = isovists.size() > (size_t)visibleIsovists ? isovists.size() - visibleIsovists : 0;

    // everything shown is rendered into a cached FBO, re-rendered only when an isovist, a display setting or the view changes
    const int w = ofGetViewportWidth(), h = ofGetViewportHeight();
    const ofMatrix4x4 view = splat.cam.getModelViewMatrix(), proj = splat.cam.getProjectionMatrix();
    std::vector<size_t> sig;
    sig.push_back((size_t)splat.showModelHits | ((size_t)splat.showMaxHits << 1) | ((size_t)splat.showRadials << 2) | ((size_t)splat.showPlaneIsovist << 3));
    sig.push_back((size_t)splat.getIsovistResolution());
    sig.push_back((size_t)(splat.renderScale * 1000.f));
    for (size_t i = first; i < isovists.size(); i++) {
        const auto & iso = isovists[i];
        sig.push_back((size_t)iso.modelMesh.getVertices().data());
        sig.push_back((size_t)iso.modelMesh.getNumVertices());
        sig.push_back((size_t)iso.maxMesh.getNumVertices());
        sig.push_back((size_t)iso.modelRadialMesh.getNumVertices());
        sig.push_back((size_t)iso.planeMesh.getNumVertices());
        sig.push_back((size_t)(iso.origin.x * 100.f) ^ ((size_t)(iso.origin.y * 100.f) << 12) ^ ((size_t)(iso.origin.z * 100.f) << 24));
    }
    const bool direct = splat.syncSort || w <= 0 || h <= 0; // image export renders directly
    if (direct) {
        isoCacheValid = false;
        splat.cam.begin();
        ofEnableAlphaBlending();
        ofDisableDepthTest();
        for (size_t i = first; i < isovists.size(); i++) splat.drawIsovist(isovists[i]);
        splat.cam.end();
        return;
    }
    const bool stale = !isoCacheValid || !isoCache.isAllocated() || isoCache.getWidth() != w || isoCache.getHeight() != h
        || sig != isoCacheSig || memcmp(&view, &isoCacheView, sizeof(view)) != 0 || memcmp(&proj, &isoCacheProj, sizeof(proj)) != 0;
    if (stale) {
        if (!isoCache.isAllocated() || isoCache.getWidth() != w || isoCache.getHeight() != h) isoCache.allocate(w, h, GL_RGBA);
        isoCache.begin();
        ofClear(0, 0, 0, 0);
        splat.cam.begin();
        ofEnableAlphaBlending();
        ofDisableDepthTest();
        for (size_t i = first; i < isovists.size(); i++) splat.drawIsovist(isovists[i]);
        splat.cam.end();
        isoCache.end();
        isoCacheSig = sig;
        isoCacheView = view;
        isoCacheProj = proj;
        isoCacheValid = true;
    }
    ofPushStyle();
    ofDisableDepthTest();
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA); // the cache holds colour already multiplied by its alpha
    ofSetColor(255);
    isoCache.draw(0, 0, w, h);
    ofPopStyle();
    ofEnableAlphaBlending();
}

//--------------------------------------------------------------
void ofApp::drawGrid(){
    splat.cam.begin();
    splat.drawGrid();
    splat.cam.end();
}

//--------------------------------------------------------------
void ofApp::drawAxes(){
    if (!showAxes) return;
    splat.cam.begin();
    ofDisableDepthTest();
    splat.drawAxes();
    splat.cam.end();
}

//--------------------------------------------------------------
// spinner shown while the model loads on its background thread
void ofApp::drawLoading(){
    ofBackground(0);
    const float cx = ofGetWidth() * 0.5f;
    const float cy = ofGetHeight() * 0.5f;
    const float t = ofGetElapsedTimef();
    const int dots = 12;
    const float radius = 40.f;

    ofPushStyle();
    ofEnableAlphaBlending();
    for (int i = 0; i < dots; i++) {
        const float a = TWO_PI * i / dots;
        // brightness trails behind a head that rotates once per second
        float phase = std::fmod(t - (float)i / dots, 1.f);
        if (phase < 0.f) phase += 1.f;
        ofSetColor(255, 255, 255, 40 + 215 * (1.f - phase));
        ofDrawCircle(cx + std::cos(a) * radius, cy + std::sin(a) * radius, 5.f);
    }
    ofSetColor(255);
    const std::string msg = !loadMessage.empty() ? loadMessage
        : std::string(importing ? "Please wait, scanning file" : "Please wait, loading model") + std::string((int)(t * 2.f) % 4, '.');
    ofDrawBitmapString(msg, cx - 100.f, cy + radius + 40.f);
    ofPopStyle();
}

// ---------------------------------------------------------------
// Input
// ---------------------------------------------------------------

//--------------------------------------------------------------
void ofApp::keyPressed(int key){
    // secret control: space pauses / restarts the clock that picks a new random origin automatically (manual 'i' still works)
    if (key == ' ') {
        autoIsovistPaused = !autoIsovistPaused;
        if (!autoIsovistPaused) lastIsovistTime = ofGetElapsedTimef(); // restart the interval from now
    }

    // isovist creation and settings (settings apply to the next isovist)
    if (key == 'i') addRandomIsovist();
    if (key == '[') splat.setIsovistMaxDistance(std::max(0.1f, splat.maxDistanceScale - 0.1f));    if (key == ']') splat.setIsovistMaxDistance(splat.maxDistanceScale + 0.1f);
    if (key == ',') splat.setIsovistResolution(splat.getIsovistResolution() / 2);
    if (key == '.') splat.setIsovistResolution(splat.getIsovistResolution() * 2);
    if (key == '9') splat.setIsovistPlaneHeight(splat.getIsovistPlaneHeight() - 0.05f);
    if (key == '0') splat.setIsovistPlaneHeight(splat.getIsovistPlaneHeight() + 0.05f);

    // what is displayed (applies to every isovist on screen straight away)
    if (key == 'r') splat.showRadials = !splat.showRadials;
    if (key == 'm') splat.showModelHits = !splat.showModelHits;
    if (key == 'x') splat.showMaxHits = !splat.showMaxHits;    if (key == 'p') splat.showPlaneIsovist = !splat.showPlaneIsovist;
    if (key == 'a') showAxes = !showAxes;
    if (key == OF_KEY_UP) setVisibleIsovists(visibleIsovists + 1);
    if (key == OF_KEY_DOWN) setVisibleIsovists(visibleIsovists - 1);
    if (key == OF_KEY_RIGHT) setAllDisplays(true);
    if (key == OF_KEY_LEFT) setAllDisplays(false);

    // camera
    if (key == 'f') splat.frameModel();
}
