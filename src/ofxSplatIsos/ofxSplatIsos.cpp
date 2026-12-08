#include "ofxSplatIsos.h"
#include "ofxSplatIsosPly.h"
#include <cstdint> // For uint32_t and uint16_t
#include <cstring> // For memcpy
#include <cmath>
#include <vector>
#include <string>
#include <thread>
#include <limits>
#include <algorithm>

// radiance / color stuff passed through
// with indices now, the number of points could be reduced from 6 to 4 per splat

static const std::string shaderPath("shaders/");
static const int kSplatTexels = 4;            // RGBA32F texels per splat in the texture buffer
static const int kSplatFloats = kSplatTexels * 4;
static const int kShTexels = 12;              // RGBA16F texels per splat (SH rest, half floats)
static const int kShHalves = kShTexels * 4;

//--------------------------------------------------------------
void ofxSplatIsos::setup(string pointCloud){
	shader.load(shaderPath+"vert.glsl", shaderPath+"frag.glsl");
	shader.bindDefaults();

	startLoad(pointCloud);
}

//--------------------------------------------------------------
void ofxSplatIsos::startLoad(const std::string & path){
	stopSort();
	loaded = false;
	parsed = false;
	loadFailed = false;
	loadError.clear();
	loader = std::make_shared<ofxSplatIsosLoader>();
	loader->owner = this;
	loader->filename = ofFilePath::isAbsolute(path) ? path : ofToDataPath(path, true);
	modelPath = loader->filename;
	loader->startThread();
}

//--------------------------------------------------------------
// stops everything that touches the current model, then clears it. Main thread only.
void ofxSplatIsos::unload(){
	stopSort(); // the sort thread reads vertices
	if (loader) loader->waitForThread(true);

	// a running asynchronous isovist needs the main thread to feed it faces; drive it to completion
	while (isovistJob) {
		updateIsovistJob(true);
		if (isovistJob) std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	hasFinishedIsovist = false;
	finishedIsovist = Isovist();

	loaded = false;
	parsed = false;
	loadFailed = false;
	loader.reset();
	vertices.clear();
	vertices.shrink_to_fit();
	std::vector<float>().swap(loadedData);
	releaseSplatGpu();
	drawIndices.clear();
	drawDepth.clear();
	drawKeyValid = false;
	tightRadius = 0.f;
	boundingRadius = 0.f;
	boundingCenter = glm::vec3(0.f);
	modelMin = glm::vec3(0.f);
	modelMax = glm::vec3(0.f);
}

//--------------------------------------------------------------
void ofxSplatIsos::load(const std::string & path){
	cropActive = false;
	unload();
	startLoad(path);
}

//--------------------------------------------------------------
void ofxSplatIsosLoader::threadedFunction(){
    if (preview) {
        try {
            owner->parsePreview(filename);
        } catch (const std::exception & e) {
            owner->previewError = std::string("could not read ") + filename + ": " + e.what();
            owner->previewFailed = true;
        } catch (...) {
            owner->previewError = "could not read " + filename;
            owner->previewFailed = true;
        }
        owner->previewDone = true;
        return;
    }
	try {
		owner->parseModel(filename);
	} catch (const std::exception & e) {
		owner->loadError = std::string("could not read ") + filename + ": " + e.what();
		owner->loadFailed = true;
	} catch (...) {
		owner->loadError = "could not read " + filename;
		owner->loadFailed = true;
	}
	owner->parsed = true;
}

//--------------------------------------------------------------
ofxSplatIsos::~ofxSplatIsos(){
	stopSort();
	if (loader) loader->waitForThread(true);
	if (previewLoader) previewLoader->waitForThread(true);
	if (isovistWorker) isovistWorker->waitForThread(true);
}

//--------------------------------------------------------------
void ofxSplatIsos::parseModel(const std::string & filename){

    ofxSplatIsosPly::PlyFile ply(filename);

     // Create accessors
     const auto x = ply.accessor<float>("x");
     const auto y = ply.accessor<float>("y");
     const auto z = ply.accessor<float>("z");
     const bool linearOpacity = !ply.hasProperty("opacity") && ply.hasProperty("opacity_linear"); // already 0..1, no sigmoid
     const auto opacity = ply.accessor<float>(linearOpacity ? "opacity_linear" : "opacity");
     const auto scale_0 = ply.accessor<float>("scale_0");
     const auto scale_1 = ply.accessor<float>("scale_1");
     const auto scale_2 = ply.accessor<float>("scale_2");
     const auto rot_qw = ply.accessor<float>("rot_0");
     const auto rot_qx = ply.accessor<float>("rot_1");
     const auto rot_qy = ply.accessor<float>("rot_2");
     const auto rot_qz = ply.accessor<float>("rot_3");
     // Spherical harmonics accessors
     const auto f_dc_0 = ply.accessor<float>("f_dc_0");
     const auto f_dc_1 = ply.accessor<float>("f_dc_1");
     const auto f_dc_2 = ply.accessor<float>("f_dc_2");
    
     std::vector<ofxSplatIsosPly::PlyAccessor<float>> sh;
    const bool hasSh = ply.hasProperty("f_rest_0");
    std::vector<size_t> shDest;
    if (hasSh) {
        size_t nRest = 0;
        while (nRest < 45 && ply.hasProperty("f_rest_" + std::to_string(nRest))) ++nRest;
        const size_t perChannel = std::min<size_t>(nRest / 3, 15); // coefficients per colour channel in the file
        for (size_t ch = 0; ch < 3; ++ch) {
            for (size_t k = 0; k < perChannel; ++k) {
                sh.push_back(ply.accessor<float>("f_rest_" + std::to_string(ch * perChannel + k)));
                shDest.push_back(ch * 15 + k);
            }
        }
    }
    const size_t total = ply.num_vertices();

    // file position -> model position (axis remap chosen in the import phase; identity by default)
    auto pos = [&](size_t r) -> glm::vec3 {
        const float raw[3] = { x(r), y(r), z(r) };
        return glm::vec3(axisSign[0] * raw[axisMap[0]], axisSign[1] * raw[axisMap[1]], axisSign[2] * raw[axisMap[2]]);
    };

    // rows to keep: everything, or only the splats inside the import box (model axes)
    std::vector<uint32_t> keep;
    keep.reserve(total);
    for (size_t r = 0; r < total; ++r) {
        if (cropActive) {
            const glm::vec3 p = pos(r);
            if (p.x < cropMin.x || p.x > cropMax.x || p.y < cropMin.y || p.y > cropMax.y || p.z < cropMin.z || p.z > cropMax.z) continue;
        }
        keep.push_back((uint32_t)r);
    }
    const size_t n = keep.size();

    // centre of the model (positions are stored recentred)
    double cx = 0, cy = 0, cz = 0;
    for (size_t k = 0; k < n; ++k) {
        const glm::vec3 p = pos(keep[k]);
        cx += p.x; cy += p.y; cz += p.z;
    }
    if (n) { cx /= (double)n; cy /= (double)n; cz /= (double)n; }
    if (cropActive) cz = cropBaseZ; // the base of the crop box sits at z = 0
    else if (n) {
        // no import box: use the base of the automatic box (q1 - 3 IQR, clamped to the extent), as the import preview does
        std::vector<float> zs(n);
        for (size_t k = 0; k < n; ++k) zs[k] = pos(keep[k]).z;
        std::sort(zs.begin(), zs.end());
        const float q1 = zs[(size_t)std::round(0.25 * (double)(n - 1))], q3 = zs[(size_t)std::round(0.75 * (double)(n - 1))];
        cz = std::max(q1 - 3.f * (q3 - q1), zs.front());
    }

    // float -> IEEE half (round to nearest, clamped to the finite half range)
    auto toHalf = [](float f) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint32_t sign = (u >> 16) & 0x8000u;
        int32_t e = (int32_t)((u >> 23) & 0xFF) - 127 + 15;
        uint32_t m = u & 0x7FFFFFu;
        if (((u >> 23) & 0xFF) == 0xFF) return (uint16_t)(sign | (m ? 0x7E00u : 0x7C00u));
        if (e >= 31) return (uint16_t)(sign | 0x7BFFu);
        if (e <= 0) {
            if (e < -10) return (uint16_t)sign;
            m |= 0x800000u;
            uint32_t shift = (uint32_t)(14 - e);
            uint32_t h = m >> shift;
            if ((m >> (shift - 1)) & 1u) h++;
            return (uint16_t)(sign | h);
        }
        uint32_t h = sign | ((uint32_t)e << 10) | (m >> 13);
        if (m & 0x1000u) h++;
        return (uint16_t)h;
    };

    vertices.clear();
    vertices.reserve(n);
    loadedData.assign(n * kSplatFloats, 0.f);
    loadedSh.assign(n * kShHalves, 0);

    for (size_t k = 0; k < n; ++k) {
        const size_t row = keep[k]; // source row in the file

        VertexData v;
        const glm::vec3 mp = pos(row);
        v.x = (float)(mp.x - cx);
        v.y = (float)(mp.y - cy);
        v.z = (float)(mp.z - cz);
        v.opacity = linearOpacity ? std::min(std::max(opacity(row), 0.f), 1.f) : 1.f / (1.f + std::exp(-opacity(row)));
        vertices.push_back(v);

        double scale[3] = { exp(scale_0(row)), exp(scale_1(row)), exp(scale_2(row)) };

        // quantise the rotation to bytes like the reference splat viewer
        glm::quat quaternion(rot_qw(row), rot_qx(row), rot_qy(row), rot_qz(row));
        glm::quat nq = glm::normalize(quaternion);
        float q[4] = { nq.x, nq.y, nq.z, nq.w };
        uint8_t bytes[4];
        for (int j = 0; j < 4; j++) {
            float c = std::min(std::max(q[j] * 128.0f + 128.0f, 0.0f), 255.0f);
            bytes[j] = static_cast<uint8_t>(c);
        }
        double rot[4] = {   // (w, x, y, z); bytes[] holds x, y, z, w
            (float)(bytes[3] - 128) / 128.0,
            (float)(bytes[0] - 128) / 128.0,
            (float)(bytes[1] - 128) / 128.0,
            (float)(bytes[2] - 128) / 128.0
        };

        double M[9];
        M[0] = 1.0 - 2.0 * (rot[2] * rot[2] + rot[3] * rot[3]);
        M[1] = 2.0 * (rot[1] * rot[2] + rot[0] * rot[3]);
        M[2] = 2.0 * (rot[1] * rot[3] - rot[0] * rot[2]);
        M[3] = 2.0 * (rot[1] * rot[2] - rot[0] * rot[3]);
        M[4] = 1.0 - 2.0 * (rot[1] * rot[1] + rot[3] * rot[3]);
        M[5] = 2.0 * (rot[2] * rot[3] + rot[0] * rot[1]);
        M[6] = 2.0 * (rot[1] * rot[3] + rot[0] * rot[2]);
        M[7] = 2.0 * (rot[2] * rot[3] - rot[0] * rot[1]);
        M[8] = 1.0 - 2.0 * (rot[1] * rot[1] + rot[2] * rot[2]);
        for (int j = 0; j < 9; ++j) M[j] *= scale[j / 3];

        float sigma[6];
        sigma[0] = (float)(M[0] * M[0] + M[3] * M[3] + M[6] * M[6]);
        sigma[1] = (float)(M[0] * M[1] + M[3] * M[4] + M[6] * M[7]);
        sigma[2] = (float)(M[0] * M[2] + M[3] * M[5] + M[6] * M[8]);
        sigma[3] = (float)(M[1] * M[1] + M[4] * M[4] + M[7] * M[7]);
        sigma[4] = (float)(M[1] * M[2] + M[4] * M[5] + M[7] * M[8]);
        sigma[5] = (float)(M[2] * M[2] + M[5] * M[5] + M[8] * M[8]);

        // visible radius bound: sqrt(trace) >= the largest standard deviation (trace = sum of eigenvalues), and the quad is cut at
        // about 2-3 sigma of the drawn Gaussian, so 4 x that is a safe upper bound. The trace is unchanged by the axis permutation below.
        vertices.back().extent = 4.f * std::sqrt(sigma[0] + sigma[3] + sigma[5]);

        // rotate the covariance into the model axes: S' = P S P^T for the signed axis permutation P
        {
            const double Sm[3][3] = { { sigma[0], sigma[1], sigma[2] }, { sigma[1], sigma[3], sigma[4] }, { sigma[2], sigma[4], sigma[5] } };
            auto S = [&](int i, int j) { return (float)(axisSign[i] * axisSign[j] * Sm[axisMap[i]][axisMap[j]]); };
            sigma[0] = S(0, 0); sigma[1] = S(0, 1); sigma[2] = S(0, 2);
            sigma[3] = S(1, 1); sigma[4] = S(1, 2); sigma[5] = S(2, 2);
        }

        // float record, kSplatTexels RGBA32F texels (unpacked by loadSplat() in vert.glsl):
        //   texel 0: x y z r | 1: g b a sigma0 | 2: sigma1 sigma2 sigma3 sigma4 | 3: sigma5
        float * o = &loadedData[k * kSplatFloats];
        o[0] = v.x;  o[1] = v.y;  o[2] = v.z;  o[3] = f_dc_0(row);
        o[4] = f_dc_1(row); o[5] = f_dc_2(row); o[6] = v.opacity; o[7] = sigma[0];
        o[8] = sigma[1]; o[9] = sigma[2]; o[10] = sigma[3]; o[11] = sigma[4];
        o[12] = sigma[5];

        // SH rest as half floats: 12 RGBA16F texels (45 values + padding)
        uint16_t * h = &loadedSh[k * kShHalves];
        for (size_t j = 0; j < sh.size(); ++j) h[shDest[j]] = toHalf(sh[j](row));
    }
}

//--------------------------------------------------------------
// Import preview: a subsampled scan of the file (positions + colours), used to choose a crop box before the full load.
// The box is set per axis as a percentile range of the splat positions, so far-away outliers do not stretch the sliders.
static const size_t kPreviewSamples = 400000;

void ofxSplatIsos::parsePreview(const std::string & filename){
    ofxSplatIsosPly::PlyFile ply(filename);
    const auto x = ply.accessor<float>("x");
    const auto y = ply.accessor<float>("y");
    const auto z = ply.accessor<float>("z");
    const auto c0 = ply.accessor<float>("f_dc_0");
    const auto c1 = ply.accessor<float>("f_dc_1");
    const auto c2 = ply.accessor<float>("f_dc_2");

    const size_t total = ply.num_vertices();
    const size_t stride = std::max<size_t>(1, total / kPreviewSamples);
    pvTotal = total;
    pvPts.clear();
    pvCol.clear();
    pvPts.reserve(total / stride + 1);
    pvCol.reserve(total / stride + 1);
    const float SH_C0 = 0.28209479177387814f;
    glm::dvec3 sum(0.0);
    pvRaw.clear();
    pvRaw.reserve(total / stride + 1);
    for (size_t r = 0; r < total; r += stride) {
        const glm::vec3 p(x(r), y(r), z(r));
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        pvRaw.push_back(p);
        pvCol.push_back(glm::clamp(glm::vec3(0.5f + SH_C0 * c0(r), 0.5f + SH_C0 * c1(r), 0.5f + SH_C0 * c2(r)), 0.f, 1.f));
    }
    if (pvRaw.empty()) throw std::runtime_error("no splats found in the file");
    remapPreview();
}

//--------------------------------------------------------------
// pvRaw (file axes) -> pvPts (model axes), then the centre, the sorted axes and the automatic starting box
void ofxSplatIsos::remapPreview(){
    pvPts.resize(pvRaw.size());
    glm::dvec3 sum(0.0);
    for (size_t i = 0; i < pvRaw.size(); i++) {
        const glm::vec3 & r = pvRaw[i];
        pvPts[i] = glm::vec3(axisSign[0] * r[axisMap[0]], axisSign[1] * r[axisMap[1]], axisSign[2] * r[axisMap[2]]);
        sum += glm::dvec3(pvPts[i]);
    }
    pvCentre = glm::vec3(sum / (double)pvPts.size());

    for (int a = 0; a < 3; a++) {
        pvSorted[a].resize(pvPts.size());
        for (size_t i = 0; i < pvPts.size(); i++) pvSorted[a][i] = pvPts[i][a];
        std::sort(pvSorted[a].begin(), pvSorted[a].end());
    }

    // automatic starting box: quartiles +- 3 interquartile ranges on each axis (far outliers fall outside)
    for (int a = 0; a < 3; a++) {
        const auto & s = pvSorted[a];
        const float q1 = pvPercentile(a, 25.f), q3 = pvPercentile(a, 75.f);
        const float lo = q1 - 3.f * (q3 - q1), hi = q3 + 3.f * (q3 - q1);
        // slider range: the outlier-free box plus 25 % padding, clamped to the real extent. The sliders are linear in distance over it.
        const float tmin = s.front(), tmax = s.back();
        const float aLo = std::max(lo, tmin), aHi = std::min(hi, tmax);
        const float pad = 0.25f * (aHi - aLo);
        pvRangeMin[a] = std::max(tmin, aLo - pad);
        pvRangeMax[a] = std::min(tmax, aHi + pad);
        const float span = std::max(pvRangeMax[a] - pvRangeMin[a], 1e-6f);
        pvLo[a] = 100.f * (aLo - pvRangeMin[a]) / span;
        pvHi[a] = 100.f * (aHi - pvRangeMin[a]) / span;
    }
}

//--------------------------------------------------------------
float ofxSplatIsos::pvPercentile(int axis, float pct) const {
    const auto & s = pvSorted[axis];
    if (s.empty()) return 0.f;
    const float t = std::max(0.f, std::min(pct, 100.f)) * 0.01f * (float)(s.size() - 1);
    return s[(size_t)std::round(t)];
}

//--------------------------------------------------------------
void ofxSplatIsos::beginImport(const std::string & path, bool keepAxes){
    cancelImport();
    if (!keepAxes) {
        // files are assumed to have file Y as the up axis: model X = file X, model Y = file Z, model Z = -file Y (a pure rotation)
        axisMap[0] = 0; axisSign[0] = 1.f;
        axisMap[1] = 2; axisSign[1] = 1.f;
        axisMap[2] = 1; axisSign[2] = -1.f;
    }
    previewDone = false;
    previewFailed = false;
    previewError.clear();
    previewPath = ofFilePath::isAbsolute(path) ? path : ofToDataPath(path, true);
    previewLoader = std::make_shared<ofxSplatIsosLoader>();
    previewLoader->owner = this;
    previewLoader->preview = true;
    previewLoader->filename = previewPath;
    previewLoader->startThread();
}

//--------------------------------------------------------------
void ofxSplatIsos::cancelImport(){
    if (previewLoader) previewLoader->waitForThread(true);
    previewLoader.reset();
    previewDone = false;
    previewFailed = false;
    pvReady = false;
    pvMesh.clear();
    std::vector<glm::vec3>().swap(pvPts);
    std::vector<glm::vec3>().swap(pvRaw);
    std::vector<glm::vec3>().swap(pvCol);
    for (int a = 0; a < 3; a++) std::vector<float>().swap(pvSorted[a]);
    pvTotal = pvKept = 0;
}

//--------------------------------------------------------------
// main thread, once the scan has finished: build the point mesh, the box, and frame the camera on the box
void ofxSplatIsos::buildPreview(bool firstView){
    pvMesh.clear();
    pvMesh.setMode(OF_PRIMITIVE_POINTS);
    pvMesh.getVertices().reserve(pvPts.size());
    for (const auto & p : pvPts) pvMesh.addVertex((p - pvCentre) * 300.f);
    pvMesh.getColors().assign(pvPts.size(), ofFloatColor(1.f));
    pvReady = true;
    updateImportBox();
    if (firstView) reframeImportView(true);
}

//--------------------------------------------------------------
// fits the crop box to the part of the window not covered by the import panels (pvInset pixels on the left)
void ofxSplatIsos::reframeImportView(bool resetOrientation){
    if (!pvReady) return;
    const glm::vec3 c(0.f); // the view is centred on the origin
    const glm::vec3 bmn = (pvBoxMin - pvCentre) * 300.f, bmx = (pvBoxMax - pvCentre) * 300.f;
    const float r = std::max(glm::length(glm::max(glm::abs(bmn), glm::abs(bmx))), 1e-3f); // reaches the farthest box corner
    const float w = (float)ofGetWidth(), h = (float)ofGetHeight();
    const float visW = std::max(1.f, w - 2.f * pvInset); // symmetric about the screen centre, so the origin stays exactly central and clear of the panel
    const float tanV = std::tan(ofDegToRad(cam.getFov()) * 0.5f);
    const float tanH = tanV * visW / h;
    const float half = std::atan(std::min(tanV, tanH));
    const float dist = r / (1.125f * std::sin(half)); // the box fills 75% of the visible height or width
    glm::vec3 up = cam.getYAxis(); // keep the current roll unless the view is being reset
    if (resetOrientation) {
        // looking along -Y from the +Y side: Z up the screen, Y toward the viewer, X to the left
        up = glm::vec3(0.f, 0.f, 1.f);
        const float tilt = ofDegToRad(45.f); // raised so Y runs down the screen and Y and Z look about equally long
        cam.setPosition(c + glm::vec3(0.f, std::cos(tilt), std::sin(tilt)) * dist);
        cam.lookAt(c, up);
    }
    cam.setTarget(c);
    cam.lookAt(cam.getTarget(), up);
    cam.setDistance(dist);
    cam.setNearClip(std::max(0.1f, r * 0.01f));
    cam.setFarClip(dist + r * 20.f);}

//--------------------------------------------------------------
void ofxSplatIsos::setImportAxis(int outAxis, int srcAxis, float sign){
    if (!pvReady || outAxis < 0 || outAxis > 2 || srcAxis < 0 || srcAxis > 2) return;
    for (int j = 0; j < 3; j++) {
        if (j != outAxis && axisMap[j] == srcAxis) axisMap[j] = axisMap[outAxis]; // swap so the axes stay distinct
    }
    axisMap[outAxis] = srcAxis;
    axisSign[outAxis] = sign < 0.f ? -1.f : 1.f;
    remapPreview();
    buildPreview(false);
}

//--------------------------------------------------------------
void ofxSplatIsos::swapImportAxes(int a, int b){
    if (!pvReady || a < 0 || a > 2 || b < 0 || b > 2 || a == b) return;
    std::swap(axisMap[a], axisMap[b]);
    std::swap(axisSign[a], axisSign[b]);
    remapPreview();
    buildPreview(false);
}

//--------------------------------------------------------------
void ofxSplatIsos::flipImportAxis(int a){
    if (!pvReady || a < 0 || a > 2) return;
    axisSign[a] = -axisSign[a];
    remapPreview();
    buildPreview(false);
}

//--------------------------------------------------------------
void ofxSplatIsos::updateImportBox(){
    if (!pvReady) return;
    for (int a = 0; a < 3; a++) {
        pvLo[a] = std::max(0.f, std::min(pvLo[a], 100.f));
        pvHi[a] = std::max(pvLo[a], std::min(pvHi[a], 100.f));
        pvBoxMin[a] = pvRangeMin[a] + pvLo[a] * 0.01f * (pvRangeMax[a] - pvRangeMin[a]);
        pvBoxMax[a] = pvRangeMin[a] + pvHi[a] * 0.01f * (pvRangeMax[a] - pvRangeMin[a]);
    }
    auto & cols = pvMesh.getColors();
    size_t inside = 0;
    for (size_t i = 0; i < pvPts.size(); i++) {
        const glm::vec3 & p = pvPts[i];
        const bool in = p.x >= pvBoxMin.x && p.x <= pvBoxMax.x && p.y >= pvBoxMin.y && p.y <= pvBoxMax.y && p.z >= pvBoxMin.z && p.z <= pvBoxMax.z;
        if (in) {
            inside++;
            cols[i] = ofFloatColor(pvCol[i].r, pvCol[i].g, pvCol[i].b, 1.f);
        } else {
            cols[i] = ofFloatColor(0.5f, 0.5f, 0.5f, 0.15f);
        }
    }
    pvKept = (size_t)((double)inside * (double)pvTotal / (double)std::max<size_t>(1, pvPts.size()));
}

//--------------------------------------------------------------
void ofxSplatIsos::setImportRange(int axis, float loPct, float hiPct){
    if (axis < 0 || axis > 2) return;
    pvLo[axis] = loPct;
    pvHi[axis] = hiPct;
    updateImportBox();
    reframeImportView();
}

//--------------------------------------------------------------
void ofxSplatIsos::setImportTrim(float percent){
    const float t = std::max(0.f, std::min(percent, 98.f)) * 0.5f;
    for (int a = 0; a < 3; a++) { pvLo[a] = t; pvHi[a] = 100.f - t; }
    updateImportBox();
}

//--------------------------------------------------------------
void ofxSplatIsos::drawImportPreview(){
    if (!pvReady) return;
    ofPushStyle();
    ofEnableAlphaBlending();
    ofDisableDepthTest();
    glPointSize(2.f * renderScale);
    pvMesh.draw();

    const glm::vec3 mn = (pvBoxMin - pvCentre) * 300.f, mx = (pvBoxMax - pvCentre) * 300.f;
    ofNoFill();
    ofSetLineWidth(2.f * renderScale);
    ofSetColor(80, 255, 140);
    ofDrawBox((mn + mx) * 0.5f, mx.x - mn.x, mx.y - mn.y, mx.z - mn.z);

    // unit grid on the base of the box: one cell = one displayed unit (x10 steps keep it readable), so the unit scale slider is visible
    {
        float step = 300.f / std::max(unitScale, 1e-6f);
        const float span = std::max(mx.x - mn.x, mx.y - mn.y);
        while (span / step > 60.f) step *= 10.f;
        ofSetLineWidth(1.f * renderScale);
        ofSetColor(0, 190, 255, 110);
        for (float x = std::ceil(mn.x / step) * step; x <= mx.x; x += step) ofDrawLine(glm::vec3(x, mn.y, mn.z), glm::vec3(x, mx.y, mn.z));
        for (float y = std::ceil(mn.y / step) * step; y <= mx.y; y += step) ofDrawLine(glm::vec3(mn.x, y, mn.z), glm::vec3(mx.x, y, mn.z));
        ofSetLineWidth(2.f * renderScale);
    }

    // labelled model axes from the model origin (the centre of the kept splats)
    const float len = std::max(mx.x - mn.x, std::max(mx.y - mn.y, mx.z - mn.z)) * 0.35f;
    ofSetLineWidth(4.f * renderScale);
    ofSetColor(255, 60, 60);   ofDrawLine(glm::vec3(0.f), glm::vec3(len, 0.f, 0.f));
    ofSetColor(60, 255, 60);   ofDrawLine(glm::vec3(0.f), glm::vec3(0.f, len, 0.f));
    ofSetColor(80, 120, 255);  ofDrawLine(glm::vec3(0.f), glm::vec3(0.f, 0.f, len));
    ofSetColor(255, 60, 60);   ofDrawBitmapString("X", glm::vec3(len * 1.05f, 0.f, 0.f));
    ofSetColor(60, 255, 60);   ofDrawBitmapString("Y", glm::vec3(0.f, len * 1.05f, 0.f));
    ofSetColor(80, 120, 255);  ofDrawBitmapString("Z", glm::vec3(0.f, 0.f, len * 1.05f));
    ofPopStyle();
}

//--------------------------------------------------------------
// replaces the model with the splats inside the chosen box (the box edges at 0 % / 100 % are open, so true extremes are kept)
void ofxSplatIsos::applyImport(){
    if (!pvReady || pvKept == 0) return;
    const float inf = std::numeric_limits<float>::infinity();
    for (int a = 0; a < 3; a++) {
        cropMin[a] = (pvLo[a] <= 0.f && pvRangeMin[a] <= pvSorted[a].front()) ? -inf : pvBoxMin[a]; // an end at the true extreme is left open
        cropMax[a] = (pvHi[a] >= 100.f && pvRangeMax[a] >= pvSorted[a].back()) ? inf : pvBoxMax[a];
    }
    const std::string path = previewPath;
    cropBaseZ = pvBoxMin.z;
    cancelImport();
    unload();
    cropActive = true;
    startLoad(path);
}

//--------------------------------------------------------------
void ofxSplatIsos::releaseSplatGpu(){
    sortValid = false;
    mainOrderOnVbo = false;
    if (splatDataTex) glDeleteTextures(1, &splatDataTex);
    if (splatDataBuf) glDeleteBuffers(1, &splatDataBuf);
    if (splatShTex) glDeleteTextures(1, &splatShTex);
    if (splatShBuf) glDeleteBuffers(1, &splatShBuf);
    splatShTex = splatShBuf = 0;
    if (splatOrderVbo) glDeleteBuffers(1, &splatOrderVbo);
    if (splatVao) glDeleteVertexArrays(1, &splatVao);
    splatDataTex = splatDataBuf = splatOrderVbo = splatVao = 0;
}

//--------------------------------------------------------------
// main thread: uploads the per-splat records once, as a texture buffer (kSplatTexels RGBA32F texels per splat).
// Drawing is instanced (see drawSplats), so nothing is stored per quad corner.
bool ofxSplatIsos::uploadModel(){
    releaseSplatGpu();

    GLint maxTexels = 0;
    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &maxTexels);
    if (vertices.size() * (size_t)kShTexels > (size_t)maxTexels) {
        loadError = "model has too many splats for this GPU (" + std::to_string(vertices.size()) + ")";
        loadFailed = true;
        std::vector<float>().swap(loadedData);
        std::vector<uint16_t>().swap(loadedSh);
        return false;
    }

    glGenBuffers(1, &splatDataBuf);
    glBindBuffer(GL_TEXTURE_BUFFER, splatDataBuf);
    glBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)(loadedData.size() * sizeof(float)), loadedData.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);

    glGenTextures(1, &splatDataTex);
    glBindTexture(GL_TEXTURE_BUFFER, splatDataTex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, splatDataBuf);
    glBindTexture(GL_TEXTURE_BUFFER, 0);

    glGenBuffers(1, &splatShBuf);
    glBindBuffer(GL_TEXTURE_BUFFER, splatShBuf);
    glBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)(loadedSh.size() * sizeof(uint16_t)), loadedSh.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_TEXTURE_BUFFER, 0);

    glGenTextures(1, &splatShTex);
    glBindTexture(GL_TEXTURE_BUFFER, splatShTex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA16F, splatShBuf);
    glBindTexture(GL_TEXTURE_BUFFER, 0);

    glGenVertexArrays(1, &splatVao);
    glGenBuffers(1, &splatOrderVbo);

    std::vector<float>().swap(loadedData);
    std::vector<uint16_t>().swap(loadedSh);
    return true;
}

//--------------------------------------------------------------
// draws the splats listed in `order` (splat indices, back to front) as instanced quads. `s` must already be begun.
// The only per-instance attribute is the splat index; the quad corners come from gl_VertexID in the vertex shader.
void ofxSplatIsos::drawSplats(ofShader & s, const unsigned int * order, size_t count, bool reuseOrderVbo){
    if (!splatVao || !count) return;
    const int loc = s.getAttributeLocation("splatIndex"); // looked up every time: the shader may have been reloaded
    if (loc < 0) return;

    glBindVertexArray(splatVao);
    glBindBuffer(GL_ARRAY_BUFFER, splatOrderVbo);
    if (!reuseOrderVbo) {
        const GLsizeiptr bytes = (GLsizeiptr)(count * sizeof(unsigned int));
        glBufferData(GL_ARRAY_BUFFER, bytes, nullptr, GL_STREAM_DRAW); // orphan: the GPU may still be reading the old order
        glBufferSubData(GL_ARRAY_BUFFER, 0, bytes, order);
        mainOrderOnVbo = (order == sortOrder.data()); // other callers (isovist) overwrite the main order
    }
    glEnableVertexAttribArray(loc);
    glVertexAttribIPointer(loc, 1, GL_UNSIGNED_INT, 0, nullptr);
    glVertexAttribDivisor(loc, 1);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, splatDataTex);
    s.setUniform1i("splatData", 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_BUFFER, splatShTex);
    s.setUniform1i("splatSh", 1);

    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, (GLsizei)count);

    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glVertexAttribDivisor(loc, 0);
    glDisableVertexAttribArray(loc);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
}

//--------------------------------------------------------------
void ofxSplatIsos::update(){
    if (previewLoader && previewDone && !pvReady && !previewFailed) {
        previewLoader->waitForThread(false);
        buildPreview();
    }
    if (!loaded && parsed && !loadFailed) {
        loader->waitForThread(false);
        if (vertices.empty()) {
            loadError = "no splats found in the file";
            loadFailed = true;
        } else {
            if (uploadModel()) loaded = true;
        }
    }
    if (loaded) updateIsovistJob();

    if (hotReloadShaders && ofGetFrameNum() % 60 == 0){
        shader.load(shaderPath+"vert.glsl", shaderPath+"frag.glsl");
        shader.bindDefaults();
    }
}


//--------------------------------------------------------------
void ofxSplatIsos::computeBoundingSphere(){
    const float scaler = 300.f;
    if (vertices.empty()) return;

    glm::vec3 mn(std::numeric_limits<float>::max());
    glm::vec3 mx(std::numeric_limits<float>::lowest());
    for (const auto & v : vertices) {
        const glm::vec3 p(v.x, v.y, v.z);
        mn = glm::min(mn, p);
        mx = glm::max(mx, p);
    }
    const glm::vec3 c = (mn + mx) * 0.5f;

    float r2 = 0.f;
    for (const auto & v : vertices) {
        r2 = std::max(r2, glm::length2(glm::vec3(v.x, v.y, v.z) - c));
    }

    boundingCenter = c * scaler;
    modelMin = mn * scaler;
    modelMax = mx * scaler;
    tightRadius = std::sqrt(r2) * scaler;
    boundingRadius = tightRadius * boundingScale;
}

//--------------------------------------------------------------
void ofxSplatIsos::setupBoundingSphere(float sampleScale){
    boundingScale = std::max(sampleScale, 1.f);
    computeBoundingSphere();
}

//--------------------------------------------------------------
void ofxSplatIsos::frameModel(float margin){
    if (tightRadius <= 0.f) computeBoundingSphere();
    if (tightRadius <= 0.f) return;

    // same view as reframeImportView(true): origin at the screen centre, Z up, X left, Y down the screen, 75% fit
    const float r = std::max(glm::length(glm::max(glm::abs(modelMin), glm::abs(modelMax))), 1e-3f);
    const float w = (float)ofGetWidth(), h = (float)ofGetHeight();
    const float visW = std::max(1.f, w - 2.f * pvInset);
    const float tanV = std::tan(ofDegToRad(cam.getFov()) * 0.5f);
    const float tanH = tanV * visW / h;
    const float half = std::atan(std::min(tanV, tanH));
    const float dist = r / (1.125f * std::sin(half));
    const glm::vec3 up(0.f, 0.f, 1.f);
    const float tilt = ofDegToRad(45.f);
    cam.setPosition(glm::vec3(0.f, std::cos(tilt), std::sin(tilt)) * dist);
    cam.lookAt(glm::vec3(0.f), up);
    cam.setTarget(glm::vec3(0.f));
    cam.lookAt(cam.getTarget(), up);
    cam.setDistance(dist);
    cam.setNearClip(std::max(0.1f, r * 0.01f));
    cam.setFarClip(dist + r * 20.f);
}

//--------------------------------------------------------------
void ofxSplatIsos::drawAxes(){
    const float len = tightRadius > 0.f ? tightRadius * 1.2f : 100.f;
    const glm::vec3 o(0.f); // the true model origin

    ofPushStyle();
    ofSetLineWidth(3.f * renderScale);
    ofSetColor(255, 60, 60);
    ofDrawLine(o, o + glm::vec3(len, 0, 0));
    ofSetColor(60, 255, 60);
    ofDrawLine(o, o + glm::vec3(0, len, 0));
    ofSetColor(80, 120, 255);
    ofDrawLine(o, o + glm::vec3(0, 0, len));

    ofSetColor(255, 60, 60);
    ofDrawBitmapString("X", o + glm::vec3(len * 1.05f, 0, 0));
    ofSetColor(60, 255, 60);
    ofDrawBitmapString("Y", o + glm::vec3(0, len * 1.05f, 0));
    ofSetColor(80, 120, 255);
    ofDrawBitmapString("Z", o + glm::vec3(0, 0, len * 1.05f));
    ofPopStyle();
}

//--------------------------------------------------------------
// grid lines are split into short segments so the alpha can fade smoothly towards the edge
void ofxSplatIsos::buildGrid(){
    gridRadius = tightRadius > 0.f ? tightRadius : 100.f;
    gridUnit = unitScale;
    const float extent = gridRadius * 2.5f;
    // one minor cell = one displayed unit (kept between 8 and 80 cells across the half extent by steps of x10)
    float step = 300.f / std::max(unitScale, 1e-6f);
    while (extent / step > 80.f) step *= 10.f;
    while (extent / step < 8.f) step /= 10.f;
    const int cells = (int)std::ceil(extent / step);
    const int majorEvery = 10;
    const int segs = 48;                  // segments per line
    const glm::vec3 minorCol(0.f, 0.75f, 1.f), majorCol(0.55f, 0.95f, 1.f), ringCol(0.9f, 0.4f, 1.f);

    gridMesh.clear();
    gridMesh.setMode(OF_PRIMITIVE_LINES);
    auto addSeg = [&](glm::vec2 a, glm::vec2 b, const glm::vec3 & c, float strength){
        auto fade = [&](glm::vec2 p){ return strength * std::pow(std::max(0.f, 1.f - glm::length(p) / extent), 1.6f); };
        gridMesh.addVertex(glm::vec3(a, 0.f));
        gridMesh.addColor(ofFloatColor(c.r, c.g, c.b, fade(a)));
        gridMesh.addVertex(glm::vec3(b, 0.f));
        gridMesh.addColor(ofFloatColor(c.r, c.g, c.b, fade(b)));
    };
    for (int i = -cells; i <= cells; i++) {
        const bool major = i % majorEvery == 0;
        const glm::vec3 & c = major ? majorCol : minorCol;
        const float s = major ? 0.85f : 0.35f;
        const float p = i * step;
        for (int k = 0; k < segs; k++) {
            const float t0 = -extent + 2.f * extent * k / segs;
            const float t1 = -extent + 2.f * extent * (k + 1) / segs;
            addSeg({ t0, p }, { t1, p }, c, s); // line parallel to x
            addSeg({ p, t0 }, { p, t1 }, c, s); // line parallel to y
        }
    }
    // concentric rings at every major step
    for (int r = majorEvery; r <= cells; r += majorEvery) {
        const float rad = r * step;
        const int n = 128;
        for (int k = 0; k < n; k++) {
            const float a0 = TWO_PI * k / n, a1 = TWO_PI * (k + 1) / n;
            addSeg({ std::cos(a0) * rad, std::sin(a0) * rad }, { std::cos(a1) * rad, std::sin(a1) * rad }, ringCol, 0.5f);
        }
    }
}

//--------------------------------------------------------------
void ofxSplatIsos::drawGrid(){
    if (!showGrid) return;
    if (gridMesh.getNumVertices() == 0 || (tightRadius > 0.f && tightRadius != gridRadius) || gridUnit != unitScale) buildGrid();
    ofPushStyle();
    ofEnableAlphaBlending();
    ofEnableBlendMode(OF_BLENDMODE_ADD); // overlapping lines glow
    ofDisableDepthTest();
    ofSetLineWidth(1.f * renderScale);
    ofPushMatrix();
    ofTranslate(0.f, 0.f, 0.f); // grid is level with the sample plane at Z = 0 (the crop box base after a crop)
    gridMesh.draw();
    ofPopMatrix();
    ofPopStyle();
}

//--------------------------------------------------------------
glm::vec3 ofxSplatIsos::randomPointOnBoundingSphere(){
    if (boundingRadius <= 0.f) computeBoundingSphere();

    // uniform direction on a sphere
    const float z = ofRandom(-1.f, 1.f);
    const float a = ofRandom(0.f, TWO_PI);
    const float r = std::sqrt(1.f - z * z);
    return boundingCenter + boundingRadius * glm::vec3(r * std::cos(a), r * std::sin(a), z);
}

//--------------------------------------------------------------
glm::vec3 ofxSplatIsos::randomPointInBoundingSphere(){
    if (boundingRadius <= 0.f) computeBoundingSphere();

    // uniform direction in the upper hemisphere (Z up), radius scaled by the cube root so the volume is sampled evenly
    const float z = ofRandom(0.f, 1.f);
    const float a = ofRandom(0.f, TWO_PI);
    const float r = std::sqrt(1.f - z * z);
    const float d = boundingRadius * std::cbrt(ofRandom(0.f, 1.f));
    return boundingCenter + d * glm::vec3(r * std::cos(a), r * std::sin(a), z);
}

//--------------------------------------------------------------
// The sample plane is perpendicular to the isovist up axis (so it follows the xy / yz / xz setting) and is limited to the model
// bounds (modelMin..modelMax, which is the crop box after a crop), so origins can never fall outside the model.
float ofxSplatIsos::samplePlaneHeight() const {
    const int ua = isovistUpAxis;
    return std::max(modelMin[ua], std::min(samplePlaneZ * boundingRadius, modelMax[ua]));
}

//--------------------------------------------------------------
// fa, fb = 0..1 across the model bounds along the two in-plane axes (ua + 1, ua + 2), same axis order as the 2D isovist plane
glm::vec3 ofxSplatIsos::samplePlanePoint(float fa, float fb){
    if (boundingRadius <= 0.f) computeBoundingSphere();
    const int ua = isovistUpAxis, ax = (ua + 1) % 3, bx = (ua + 2) % 3;
    glm::vec3 p(0.f);
    p[ua] = samplePlaneHeight();
    p[ax] = modelMin[ax] + std::max(0.f, std::min(fa, 1.f)) * (modelMax[ax] - modelMin[ax]);
    p[bx] = modelMin[bx] + std::max(0.f, std::min(fb, 1.f)) * (modelMax[bx] - modelMin[bx]);
    return p;
}

//--------------------------------------------------------------
glm::vec3 ofxSplatIsos::randomPointOnSamplePlane(){
    return samplePlanePoint(ofRandom(0.f, 1.f), ofRandom(0.f, 1.f)); // uniform over the rectangle
}

//--------------------------------------------------------------
// casts a ray from the camera through screen position (x, y), intersects it with the sample plane and returns where it lands as
// fractions across the model bounds (clamped, so a click outside the box lands on its edge). False if the ray is nearly parallel
// to the plane (edge-on view) or the plane is behind the camera.
bool ofxSplatIsos::samplePlaneFromScreen(float x, float y, float & fa, float & fb){
    if (!loaded) return false;
    if (boundingRadius <= 0.f) computeBoundingSphere();
    const glm::vec3 p0 = cam.screenToWorld(glm::vec3(x, y, -1.f)); // near plane
    const glm::vec3 p1 = cam.screenToWorld(glm::vec3(x, y, 1.f));  // far plane
    const glm::vec3 dir = p1 - p0;
    const float len = glm::length(dir);
    const int ua = isovistUpAxis, ax = (ua + 1) % 3, bx = (ua + 2) % 3;
    if (len <= 0.f || std::fabs(dir[ua]) < 0.02f * len) return false; // grazing: the hit point would swing wildly
    const float t = (samplePlaneHeight() - p0[ua]) / dir[ua];
    if (t < 0.f) return false;
    const glm::vec3 hit = p0 + dir * t;
    const float ra = modelMax[ax] - modelMin[ax], rb = modelMax[bx] - modelMin[bx];
    if (ra <= 0.f || rb <= 0.f) return false;
    fa = std::max(0.f, std::min((hit[ax] - modelMin[ax]) / ra, 1.f));
    fb = std::max(0.f, std::min((hit[bx] - modelMin[bx]) / rb, 1.f));
    return true;
}

//--------------------------------------------------------------
void ofxSplatIsos::drawSamplePlane(bool force){
    if (!showSamplePlane && !force) return;
    if (boundingRadius <= 0.f) computeBoundingSphere();
    const int ua = isovistUpAxis, ax = (ua + 1) % 3, bx = (ua + 2) % 3;
    if (modelMax[ax] <= modelMin[ax] || modelMax[bx] <= modelMin[bx]) return;
    // the rectangle where origins can be chosen: the model bounds cut at the plane height
    const glm::vec3 corners[4] = { samplePlanePoint(0.f, 0.f), samplePlanePoint(1.f, 0.f), samplePlanePoint(1.f, 1.f), samplePlanePoint(0.f, 1.f) };
    ofMesh fill, edge;
    fill.setMode(OF_PRIMITIVE_TRIANGLE_FAN);
    edge.setMode(OF_PRIMITIVE_LINE_LOOP);
    for (const glm::vec3 & p : corners) {
        fill.addVertex(p);
        edge.addVertex(p);
    }
    ofPushStyle();
    ofEnableAlphaBlending();
    ofDisableDepthTest();
    ofSetColor(255, 140, 0, 70);
    fill.draw();
    ofSetColor(255, 140, 0, 255);
    ofSetLineWidth(2.f * renderScale);
    edge.draw();
    ofPopStyle();
}

//--------------------------------------------------------------
// counting sort of the splats by depth along (dx, dy, dz), back to front, into sortWork. Safe on a worker thread:
// it only reads `vertices` and uses its own buffers.
void ofxSplatIsos::sortSplats(float dx, float dy, float dz){
    const size_t n = vertices.size();
    sortDepth.resize(n);
    sortBucket.resize(n);
    sortWork.resize(n);
    float minD = std::numeric_limits<float>::max(), maxD = std::numeric_limits<float>::lowest();
    for (size_t i = 0; i < n; i++) {
        const VertexData & v = vertices[i];
        const float d = dx * v.x + dy * v.y + dz * v.z;
        sortDepth[i] = d;
        minD = std::min(minD, d);
        maxD = std::max(maxD, d);
    }
    const float range = maxD - minD;
    const float inv = range > 0.f ? 65535.f / range : 0.f;
    sortCounts.assign(65536, 0);
    for (size_t i = 0; i < n; i++) {
        uint32_t b = (uint32_t)((sortDepth[i] - minD) * inv);
        if (b > 65535u) b = 65535u;
        sortBucket[i] = (uint16_t)b;
        sortCounts[b]++;
    }
    uint32_t running = 0;
    for (size_t b = 0; b < 65536; b++) { const uint32_t c = sortCounts[b]; sortCounts[b] = running; running += c; }
    for (size_t i = 0; i < n; i++) sortWork[sortCounts[sortBucket[i]]++] = (unsigned int)i;
}

//--------------------------------------------------------------
// waits for a running background sort and discards its result. Main thread only.
void ofxSplatIsos::stopSort(){
    if (sortThread.joinable()) sortThread.join();
    sortBusy = false;
    sortReady = false;
}

//--------------------------------------------------------------
// The splats are rendered into a cached FBO that is only re-rendered when the camera, viewport, model or sort order changes;
// otherwise the cached image is just blitted. (Image export, syncSort, always renders directly.)
void ofxSplatIsos::draw(){
    if (!loaded) return;
    const int w = ofGetViewportWidth(), h = ofGetViewportHeight();
    if (syncSort || w <= 0 || h <= 0) { splatCacheValid = false; renderSplats(); return; }

    const ofMatrix4x4 view = cam.getModelViewMatrix(), proj = cam.getProjectionMatrix();
    const bool stale = !splatCacheValid || sortReady.load() || !splatCache.isAllocated()
        || splatCache.getWidth() != w || splatCache.getHeight() != h
        || memcmp(&view, &splatCacheView, sizeof(view)) != 0 || memcmp(&proj, &splatCacheProj, sizeof(proj)) != 0
        || splatCacheCount != vertices.size() || splatCacheData != (const void *)vertices.data();
    if (stale) {
        if (!splatCache.isAllocated() || splatCache.getWidth() != w || splatCache.getHeight() != h) splatCache.allocate(w, h, GL_RGBA);
        splatCache.begin();
        renderSplats();
        splatCache.end();
        splatCacheView = view;
        splatCacheProj = proj;
        splatCacheCount = vertices.size();
        splatCacheData = (const void *)vertices.data();
        splatCacheValid = true;
    }
    const GLboolean blendWas = glIsEnabled(GL_BLEND);
    ofDisableDepthTest();
    glDisable(GL_BLEND);                       // replace, exactly what the direct render onto the cleared screen produced
    ofSetColor(255);
    splatCache.draw(0, h, w, -h);              // the FBO is rendered with the camera's flipped y, so draw it flipped back
    if (blendWas) glEnable(GL_BLEND);
}

//--------------------------------------------------------------
void ofxSplatIsos::renderSplats(){
    cam.begin();
    
	//use shader program
    ofDisableDepthTest();
    //ofBackground(0);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);  // Clear
    
    glBlendFuncSeparate(
        GL_ONE_MINUS_DST_ALPHA,
        GL_ONE,
        GL_ONE_MINUS_DST_ALPHA,
        GL_ONE
    );
    glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
 
	shader.begin();

    
    
    shader.setUniformMatrix4f("view",cam.getModelViewMatrix());
    shader.setUniform2f("viewport", ofGetViewportWidth(), ofGetViewportHeight());
	shader.setUniformMatrix4f("projection", cam.getProjectionMatrix());
    shader.setUniform1f("time", ofGetElapsedTimef());
    float fov = cam.getFov();
    float viewportWidth = ofGetViewportWidth();
    float viewportHeight = ofGetViewportHeight();

    float focalLengthX = viewportWidth / (2.0f * tan(ofDegToRad(fov) / 2.0f));
    float focalLengthY = viewportHeight / (2.0f * tan(ofDegToRad(fov) / 2.0f));
    
    // I'm not convinced this is right:
	shader.setUniform2f("focal", focalLengthX, focalLengthY);
//    shader.setUniform2f("focal", 1159.5880733038064, 1164.6601287484507);

    shader.setUniform3f("cam_pos", cam.getPosition());
    {
        // model-axis direction -> file-axis direction: model[i] = axisSign[i] * file[axisMap[i]]  =>  file[axisMap[i]] = axisSign[i] * model[i]
        glm::mat3 shDir(0.f);
        for (int i = 0; i < 3; i++) shDir[i][axisMap[i]] = axisSign[i]; // glm is column-major: [column][row]
        shader.setUniformMatrix3f("shDirMat", shDir);
    }    
    
    
    // Back-to-front order. A splat's depth only depends on the third column of the view-projection matrix. The order is
    // re-sorted on a background thread when the view direction changes (the previous order is drawn meanwhile) and
    // is only uploaded to the GPU when a new order has arrived. The first sort, and any sort while syncSort is set
    // (image export), runs immediately on this thread so the drawn order is exact.
    const ofMatrix4x4 projview = cam.getProjectionMatrix() * cam.getModelViewMatrix();
    const float dirX = projview(0, 2), dirY = projview(1, 2), dirZ = projview(2, 2);
    const size_t splatCount = vertices.size();

    if (sortReady.load()) {                       // a background sort has finished: take its result
        if (sortThread.joinable()) sortThread.join();
        sortOrder.swap(sortWork);
        sortReady = false;
        sortBusy = false;
        sortValid = true;
        sortDirty = true;
    }
    const bool dirChanged = dirX != sortDirX || dirY != sortDirY || dirZ != sortDirZ;
    if (!sortValid || sortOrder.size() != splatCount || (syncSort && (dirChanged || sortBusy))) {
        stopSort();                               // wait for any running sort, then sort here
        sortSplats(dirX, dirY, dirZ);
        sortOrder.swap(sortWork);
        sortDirX = dirX; sortDirY = dirY; sortDirZ = dirZ;
        sortValid = true;
        sortDirty = true;
    } else if (dirChanged && !sortBusy) {
        sortBusy = true;
        sortDirX = dirX; sortDirY = dirY; sortDirZ = dirZ;
        sortThread = std::thread([this, dirX, dirY, dirZ]() {
            sortSplats(dirX, dirY, dirZ);
            sortReady = true;
        });
    }

    drawSplats(shader, sortOrder.data(), sortOrder.size(), mainOrderOnVbo && !sortDirty);
    mainOrderOnVbo = true;
    sortDirty = false;
	shader.end();

	cam.end();
}

