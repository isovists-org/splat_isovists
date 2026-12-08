#pragma once

#include "ofMain.h"
#include "ofxSplatIsos/ofxSplatIsos.h"
#include "ofxDatGui.h"

// Gaussian splat viewer with isovist analysis.
//
// QUICK START (the whole isovist workflow is in these few calls, see ofApp.cpp):
//   splat.setup("point_cloud.ply");            // load the model (background thread, call splat.update() each frame)
//   splat.setupBoundingSphere(1.f);            // once loaded: sphere that origins are sampled on
//   auto iso = splat.computeIsovist(origin);   // origin in model space * 300 (see splat.randomPointOnBoundingSphere())
//   iso.metrics.volume ...                     // numbers: volume, radii, hit counts
//   splat.cam.begin(); splat.drawIsovist(iso); splat.cam.end();   // draw it
//
// The isovist code itself lives in splat_Isovists.cpp.
class ofApp : public ofBaseApp {

    public:
        void setup() override;
        void update() override;
        void draw() override;
        void keyPressed(int key) override;
        void mousePressed(int x, int y, int button) override;
        void mouseDragged(int x, int y, int button) override;
        void mouseReleased(int x, int y, int button) override;

    private:
        // --- model and isovists ---
        ofxSplatIsos splat;
        bool modelReady = false;           // true once the model has loaded and the first isovist exists
        void onModelLoaded();
        void loadModelFromDialog();        // file manager -> splat.load(); clears all isovists
        void clearIsovists();
        std::string loadMessage;           // shown instead of the spinner after a failed load
        // the last maxIsovists results are kept (oldest dropped); the newest visibleIsovists are drawn
        std::deque<ofxSplatIsos::Isovist> isovists;
        int maxIsovists = 5;
        int visibleIsovists = 1;           // by default only the newest isovist is shown (up / down arrows change this)
        float lastIsovistTime = 0.f;
                bool modelEverReady = false;       // true once any model has finished loading; the gui stays hidden until then (while the first load runs)
                bool autoIsovistPaused = false;    // toggled by the space bar (not shown in the GUI): stops the automatic origin change
                bool isovistPending = false;       // an isovist has been requested and its result has not been collected yet
        float isovistMs = 0.f;             // sum of the latest isovist's sort, cull, GPU render, readback, pixel and merge stages
        void collectFinishedIsovist();
        void addIsovist(glm::vec3 origin);
        void addRandomIsovist();
        void setVisibleIsovists(int n);
        void setAllDisplays(bool on);

        // --- drawing ---
        bool showAxes = true;
        void drawScene();                  // the 3D view without any gui
        bool exportRequested = false;
        void exportViewPdf();              // high-resolution PDF of the 3D view
        void drawIsovists();
        ofFbo isoCache;                    // isovist points / radials / plane, re-rendered only when they or the view change
        ofMatrix4x4 isoCacheView, isoCacheProj;
        std::vector<size_t> isoCacheSig;
        bool isoCacheValid = false;
        void drawAxes();
        void drawGrid();
        void drawGuiBackground();
        void drawTitleBar();
        void updateWindowMode();
        void toggleFullscreen();
        ofRectangle windowedRect;          // window position and size to restore after fullscreen
        std::shared_ptr<ofxSmartFont> titleFont;
        ofImage titleLogo;
        ofxDatGuiButton * btnExit = nullptr;
        bool lastWindowed = true;
        bool draggingTitleBar = false;
        glm::ivec2 titleDragStart{0, 0};
        void drawLoading();
        // --- GUI (ofxDatGui) ---
        std::unique_ptr<ofxDatGui> gui;
        ofxDatGuiLabel * lblFps = nullptr;
        ofxDatGuiLabel * lblTime = nullptr;
        ofxDatGuiLabel * lblOrigin = nullptr;
        ofxDatGuiLabel * lblVolume = nullptr;
        ofxDatGuiLabel * lblRadMean = nullptr;
        ofxDatGuiLabel * lblRadMin = nullptr;
        ofxDatGuiLabel * lblRadMax = nullptr;
        ofxDatGuiLabel * lblModelHits = nullptr;
        ofxDatGuiLabel * lblMaxHits = nullptr;
        ofxDatGuiSlider * slResolution = nullptr;
        ofxDatGuiToggle * tgRadials = nullptr;
        ofxDatGuiToggle * tgModelHits = nullptr;
        ofxDatGuiToggle * tgMaxHits = nullptr;
        ofxDatGuiToggle * tgPlane = nullptr;
        ofxDatGuiToggle * tgAxes = nullptr;
        ofxDatGuiToggle * tgGrid = nullptr;
        ofxDatGuiToggle * tgAll = nullptr;
        int samplingMode = 1;              // 0: on sphere surface, 1: within sphere volume, 2: from sample plane
        bool resampleRequested = false;    // user changed the sampling: replace the viewed isovist as soon as possible
        bool replaceNext = false;          // the next finished isovist replaces the newest one
        ofxDatGuiButton * btnSampling = nullptr;
        ofxDatGuiButton * btnPlaneAxis = nullptr;
        ofxDatGuiToggle * tgSamplePlane = nullptr;
        ofxDatGuiSlider * slSamplePlaneZ = nullptr;
        // user-defined origin placement (sample plane sampling only): the isovist follows the cursor over the plane, a click drops it,
        // the next click picks it up again. Placing always replaces the newest isovist.
        bool userPlacement = false;        // false: timed random origins, true: the user places the origin
        bool userDropped = false;          // a click has dropped the isovist; it stays put until the next click
        bool userPlaceRequested = false;   // place at (userA, userB) as soon as the running isovist has been collected
        float userA = 0.5f, userB = 0.5f;  // origin as fractions 0..1 across the model bounds, along the plane's two axes
        glm::ivec2 clickStart{-1, -1};
        bool clickDown = false;            // left button is down and may turn out to be a click (not a camera drag)
        ofxDatGuiButton * btnPlacement = nullptr;
        ofxDatGuiSlider * slUserA = nullptr;
        ofxDatGuiSlider * slUserB = nullptr;
        bool userMode() const { return samplingMode == 2 && userPlacement; }
        void updateUserPlacement();
        void placeUserIsovist(float fa, float fb);
        bool cursorOverScene(int x, int y) const; // inside the window and not over the gui or titlebar
        void centreSamplePlane();          // plane height = middle of the model along the current up axis
        ofxDatGuiLabel * lblPoints = nullptr;
        ofxDatGuiButton * btnFullscreen = nullptr;
        ofxDatGuiSlider * slPlaneHeight = nullptr;
        ofxDatGuiSlider * slMaxDist = nullptr;
        ofxDatGuiSlider * slVisible = nullptr;
        void setupGui();
        // --- import region (two-step import: scan the file, choose a box, then load only what is inside it) ---
        bool importing = false;
        bool importSynced = false;         // sliders have been set from the automatic starting box
        std::unique_ptr<ofxDatGui> importGui;
        ofxDatGuiLabel * lblImport = nullptr;
        ofxDatGuiSlider * slTrim = nullptr;
        ofxDatGuiSlider * slUnit = nullptr;
        ofxDatGuiSlider * slLo[3] = { nullptr, nullptr, nullptr };
        ofxDatGuiSlider * slHi[3] = { nullptr, nullptr, nullptr };
        void startImport(const std::string & path, bool keepAxes = false);
        void endImport();
        void syncImportGui();
        void drawImport();
        void onImportButton(ofxDatGuiButtonEvent e);
        void onImportSlider(ofxDatGuiSliderEvent e);
        void updateGui();
        void onButton(ofxDatGuiButtonEvent e);
        void onToggle(ofxDatGuiToggleEvent e);
        void onSlider(ofxDatGuiSliderEvent e);
};
