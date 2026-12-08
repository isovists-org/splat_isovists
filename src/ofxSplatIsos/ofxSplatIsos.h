#pragma once

#include "ofMain.h"
#include "ofxSplatIsosPly.h"
#include <deque>
#include <atomic>
#include <memory>
#include <chrono>
#include <cstdint>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>


#ifndef splat_h
#define splat_h

struct VertexData {
    float x, y, z;
    float opacity;
    float extent = 0.f; // conservative radius of the visible Gaussian in splat units (used for distance culling)
    float scale[3];
    float rot[4];
    float f_dc[3];
    float f_rest[15*3];
};

class ofxSplatIsos;

// parses the PLY file and builds the vertex data off the main thread (no GL calls)
class ofxSplatIsosLoader : public ofThread {
    public:
        ofxSplatIsos * owner = nullptr;
        std::string filename;
        bool preview = false;   // true: only scan the file for the import preview (see ofxSplatIsos::parsePreview)
        void threadedFunction() override;
};



// persistent worker threads for data-parallel loops; run() blocks until every task has finished (the caller helps)
class ofxSplatIsosPool {
    public:
        explicit ofxSplatIsosPool(int workers){
            for (int i = 0; i < workers; i++) threads.emplace_back([this]{ loop(); });
        }
        ~ofxSplatIsosPool(){
            { std::lock_guard<std::mutex> lk(m); quit = true; }
            cv.notify_all();
            for (auto & t : threads) t.join();
        }
        int size() const { return (int)threads.size() + 1; } // workers plus the calling thread
        void run(int count, const std::function<void(int)> & fn){
            { std::lock_guard<std::mutex> lk(m); job = &fn; total = count; next = 0; pending = count; }
            cv.notify_all();
            work();
            std::unique_lock<std::mutex> lk(m);
            cvDone.wait(lk, [this]{ return pending == 0; });
        }
    private:
        void work(){
            for (;;) {
                const std::function<void(int)> * f;
                int i;
                {
                    std::lock_guard<std::mutex> lk(m);
                    if (next >= total) return;
                    i = next++;
                    f = job;
                }
                (*f)(i);
                std::lock_guard<std::mutex> lk(m);
                if (--pending == 0) cvDone.notify_all();
            }
        }
        void loop(){
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(m);
                    cv.wait(lk, [this]{ return quit || next < total; });
                    if (quit) return;
                }
                work();
            }
        }
        std::vector<std::thread> threads;
        std::mutex m;
        std::condition_variable cv, cvDone;
        const std::function<void(int)> * job = nullptr;
        int total = 0, next = 0, pending = 0;
        bool quit = false;
};

class ofxSplatIsosIsovistWorker : public ofThread {
    public:
        ofxSplatIsos * owner = nullptr;
        void threadedFunction() override;
};

class ofxSplatIsos {
    
    public:
    

		void setup(string pointCloud); // starts loading on a background thread; call update() every frame
				bool isLoaded() const { return loaded; }
		void load(const std::string & path);  // replaces the current model: discards all isovist state, then loads on the background thread
		bool isLoading() const { return loader && !loaded && !loadFailed; }
		bool hasLoadFailed() const { return loadFailed; }
		const std::string & getLoadError() const { return loadError; }
		void unload(); // main thread: stops background work and releases the model and all isovist state
				void parseModel(const std::string & filename); // runs on the loader thread, no GL
				~ofxSplatIsos();
				friend class ofxSplatIsosLoader;

						// --- two-step import: scan the file, choose a region (percentile box per axis), then load only the splats inside it ---
						void beginImport(const std::string & path, bool keepAxes = false);
						void cancelImport();                          // drops the scan
						void applyImport();                           // replaces the model with the splats inside the chosen box
						bool isImportReady() const { return pvReady; }
						bool hasImportFailed() const { return previewFailed; }
						const std::string & getImportError() const { return previewError; }
						void setImportTrim(float percent);            // keep the central (100 - percent) % of every axis
						void setImportRange(int axis, float loPct, float hiPct); // percentile range of one axis, 0..100
						float getImportLo(int axis) const { return pvLo[axis]; }
						float getImportHi(int axis) const { return pvHi[axis]; }
						size_t getImportTotal() const { return pvTotal; }
						size_t getImportKept() const { return pvKept; }   // estimated splats inside the box
						void drawImportPreview();                     // sampled points plus the wireframe box; expects the camera to be active
						const std::string & getModelPath() const { return modelPath; }
						void parsePreview(const std::string & filename); // loader thread, no GL
						void buildPreview(bool firstView = true);
						void updateImportBox();
						float pvPercentile(int axis, float pct) const;
						std::shared_ptr<ofxSplatIsosLoader> previewLoader;
						std::atomic<bool> previewDone{false};
						std::atomic<bool> previewFailed{false};
						std::string previewError, previewPath, modelPath;
						bool pvReady = false;
						std::vector<glm::vec3> pvPts, pvCol;          // sampled raw positions and colours
						std::vector<float> pvSorted[3];               // sorted raw coordinates per axis (first / last = true min / max)
						glm::vec3 pvCentre{0.f}, pvBoxMin{0.f}, pvBoxMax{0.f};
						float pvLo[3] = { 2.f, 2.f, 2.f };
						float pvRangeMin[3] = { 0.f, 0.f, 0.f }, pvRangeMax[3] = { 1.f, 1.f, 1.f }; // slider 0..100 % maps linearly onto this distance range
						float pvHi[3] = { 98.f, 98.f, 98.f };
						size_t pvTotal = 0, pvKept = 0;
						ofMesh pvMesh;
							bool cropActive = false;                      // parseModel keeps only splats inside cropMin..cropMax (after the axis remap)
							glm::vec3 cropMin{0.f}, cropMax{0.f};
							float cropBaseZ = 0.f;                        // model-axis z of the box base: becomes z = 0 after import

							// axis remap chosen in the import phase: model axis i = axisSign[i] * file axis axisMap[i] (positions and splat shapes)
							int axisMap[3] = { 0, 2, 1 };
							float axisSign[3] = { 1.f, 1.f, -1.f };
							std::vector<glm::vec3> pvRaw;                 // sampled positions in file axes
							void remapPreview();                          // pvRaw -> pvPts for the current axes, then the automatic box
							// model axis `outAxis` (0 = x, 1 = y, 2 = z) takes file axis `srcAxis`, negated if sign is -1. If another model axis
							// already uses that file axis it takes the one this axis had, so the three always stay distinct.
							void setImportAxis(int outAxis, int srcAxis, float sign);
							void swapImportAxes(int a, int b);            // exchange two model axes (e.g. y and z)
							void setImportViewInset(float leftPixels){ pvInset = leftPixels; }  // window width covered by the import panels
							void reframeImportView(bool resetOrientation = false);
							float pvInset = 0.f;
							void flipImportAxis(int a);                   // negate one model axis
							int getImportAxisSource(int outAxis) const { return axisMap[outAxis]; }
							float getImportAxisSign(int outAxis) const { return axisSign[outAxis]; }
		void update();
		void draw();

		ofShader shader;
		ofEasyCam cam;
        glm::vec3 sh[15];
        float camAngle =0;

        vector < VertexData > vertices;
        float drawSortMs = 0.f; // time of the last back-to-front sort in draw() (it only re-sorts when the camera moves)

        // 3D isovist (GPU cubemap distance render). Units are camera-space (splat units * 300).
        struct IsovistMetrics {
            float volume = 0;
            float meanRadius = 0;
            float minRadius = 0;
            float maxRadius = 0;
            size_t modelHits = 0;
            size_t maxHits = 0;
        };

        // one calculated isovist: its origin, metrics and result meshes
        struct Isovist {
            uint64_t id = 0;    // unique per isovist
            glm::vec3 origin = glm::vec3(0.f);
            IsovistMetrics metrics;
            ofMesh modelMesh;   // points that hit the splat model
            ofMesh maxMesh;     // points clamped to the max distance
            ofMesh modelRadialMesh;  // origin-to-hit lines, built with the isovist
            ofMesh maxRadialMesh;
            ofMesh planeMesh;
            float planeHeight = 0.f;
            float planeHalfSlab = 0.f;
            glm::vec3 planeU = glm::vec3(1.f, 0.f, 0.f); // in-plane axes of planeMesh (used to orient the origin cross)
            glm::vec3 planeV = glm::vec3(0.f, 1.f, 0.f);
            float maxDist = std::numeric_limits<float>::max(); // max isovist distance used
            float calcMs = 0.f; // time from request to result
            // per-stage timings in ms (CPU wall clock unless noted)
            struct Timings {
                float sortMs = 0.f;     // counting sort of all splats
                float cullMs = 0.f;     // per-face frustum culling, 6 faces
                float submitMs = 0.f;   // CPU time issuing face renders (index upload + draw calls)
                float gpuMs = 0.f;      // GPU time of the six face draws (GL_TIME_ELAPSED)
                float readbackMs = 0.f; // CPU time mapping/copying the PBOs (stall if GPU not done)
                float pixelMs = 0.f;    // per-pixel CPU loop, 6 faces
                float mergeMs = 0.f;    // merging thread-local meshes and metrics
                float planeMs = 0.f;    // 2D plane (built in the pixel-loop merge)
                float gpuStartMs = 0.f; // request until the first face was submitted to the GPU
            } timings;
        };

        // snapshot of one asynchronous isovist calculation
        struct IsovistJob {
            glm::vec3 origin = glm::vec3(0.f);
            int res = 0;
            size_t n = 0;
            float scaler = 300.f;
            float maxDist = 0.f;
            float minOpacity = 0.f;
            bool points = true;
            int ua = 1, ax = 2, bx = 0;
            float planeH = 0.f;
            float halfSlab = 0.f;
            // 2D plane frame (snapshot at request time): the plane passes through planeOrigin, planeN is its normal, planeU / planeV
            // span it (angles are measured from U towards V). Axis-aligned planes use unit axes; a tilt just changes these vectors.
            glm::vec3 planeOrigin = glm::vec3(0.f);
            glm::vec3 planeN = glm::vec3(0.f, 0.f, 1.f);
            glm::vec3 planeU = glm::vec3(1.f, 0.f, 0.f);
            glm::vec3 planeV = glm::vec3(0.f, 1.f, 0.f);
            std::chrono::steady_clock::time_point t0;
            int renderedFaces = 0; // faces submitted to the GPU
            int readFaces = 0;     // faces read back from the GPU
            std::atomic<int> culledFaces{0};
            std::atomic<int> suppliedFaces{0};
            std::atomic<bool> done{false};
            unsigned int queries[6] = {0, 0, 0, 0, 0, 0};
            GLsync fences[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr}; // signalled when a face's readback is done
            Isovist::Timings timings;
            std::vector<unsigned int> faceIndices[6];
            std::vector<float> faceData[6];
            std::vector<glm::vec3> pos;         // splat position relative to the origin (shader units)
            std::vector<uint32_t> sorted;       // splat indices, nearest first
            std::vector<glm::vec3> sortedRel;   // pos, in the same nearest-first order (so culling reads memory in sequence)
            Isovist result;
        };

        // asynchronous: requestIsovist starts a job (returns false if busy); popIsovist returns the finished result once
        bool requestIsovist(glm::vec3 origin);
        bool popIsovist(Isovist & out);
        Isovist computeIsovist(glm::vec3 origin); // synchronous, main thread
        bool isIsovistBusy() const { return (bool)isovistJob; }

        void setupIsovist(int res = 128);
        // sampling resolution of each cube face (res x res rays per face); applies to the next isovist
        void setIsovistResolution(int res);
        int getIsovistResolution() const { return isovistRes; }
        // 2D isovist plane: height as a fraction of the model's extent along the up axis (0 = bottom, 0.5 = half height, 1 = top)
        void setIsovistPlaneHeight(float fraction){ isovistPlaneHeight = std::max(0.f, std::min(fraction, 1.f)); }
        float getIsovistPlaneHeight() const { return isovistPlaneHeight; }
        float isovistPlaneTiltDeg = 0.f;     // tilt of the 2D plane about its first in-plane axis (0 = axis aligned)
        int isovistUpAxis = 2;               // 0 = x, 1 = y, 2 = z (the 2D isovist plane is perpendicular to this; 2 = the XY plane)
        float isovistSlabThickness = 0.02f;  // points within this fraction of the model height of the plane contribute
        // (the 2D plane and radial lines are built with the isovist itself, in runIsovistJob)
        void drawIsovistPlane(const Isovist & iso);
        bool showPlaneIsovist = false;
        glm::vec3 modelMin = glm::vec3(0.f);  // model bounds (shader units)
        glm::vec3 modelMax = glm::vec3(0.f);
        // rays that miss the model, or hit beyond the max distance, end at the max distance (red points)
        // draw*() functions expect the camera to be active (splat.cam.begin())
        void drawIsovist(const Isovist & iso);
        void drawIsovistModelHits(const Isovist & iso);
        void drawIsovistMaxHits(const Isovist & iso);
        void drawIsovistRadials(const Isovist & iso);
        void printIsovistReport(const Isovist & iso);

        // scale relative
        // sampleScale sizes the sphere origins are sampled on.
        void setupBoundingSphere(float sampleScale = 1.f);

        // place the camera so the whole model fits in view (call after the model is loaded and bounds are computed)
        void frameModel(float margin = 1.15f);
        // x (red), y (green), z (blue) axes at the model centre; expects the camera to be active
        void drawAxes();
        // fading x-y grid with major lines and rings in the z = 0 plane; expects the camera to be active
        void drawGrid();
        bool showGrid = true;
        float renderScale = 1.f;
                        bool syncSort = false;   // sort on the draw thread every time the view changes (set during image export)

        glm::vec3 randomIsovistOrigin();
        void computeBoundingSphere();
        glm::vec3 randomPointOnBoundingSphere();
        glm::vec3 randomPointInBoundingSphere();   // uniformly distributed inside the sphere volume
        glm::vec3 randomPointOnSamplePlane();      // uniformly distributed on the sample plane, inside the model bounds (crop box)
        float samplePlaneHeight() const;           // plane height along the isovist up axis, kept inside the model bounds
        glm::vec3 samplePlanePoint(float fa, float fb); // point on the plane at fractions 0..1 across the model bounds along the two in-plane axes
        bool samplePlaneFromScreen(float x, float y, float & fa, float & fb); // cursor ray hit on the plane as fractions (clamped to the bounds); false if the ray misses
        void drawSamplePlane(bool force = false);  // orange rectangle (the model bounds on the plane); expects the camera to be active
        bool showSamplePlane = false;
        float samplePlaneZ = 0.f;                  // plane height as a fraction of the sphere radius, -1..1 from the centre
        float unitScale = 1.f;                     // displayed units per splat unit; sets the grid spacing and every displayed measure
        size_t getNumSplats() const { return vertices.size(); }
        glm::vec3 boundingCenter = glm::vec3(0.f);
        float boundingRadius = 0.f;  // sampling sphere radius (tightRadius * sampleScale)
        float tightRadius = 0.f;     // minimal sphere enclosing all splat centres
        float boundingScale = 1.f;
        void startIsovistTimer(float intervalSeconds = 5.f);
        void stopIsovistTimer();

        bool showModelHits = true;
        bool showMaxHits = false;
        bool showRadials = true;    // radials draw only for surfaces whose points are also shown
        float maxDistanceScale = 2.f; // max isovist distance relative to tight model radius (2 = model diameter); <= 0 disables
        void setIsovistMaxDistance(float scale){ maxDistanceScale = scale; }
        bool hotReloadShaders = false; // true: reload the splat shader from disk once a second (for editing shaders)
        bool buildPointMeshes = true;
        float minSplatOpacity = 0.05f; // splats below this never count towards an isovist hit

    private:
        friend class ofxSplatIsosIsovistWorker;
        ofMesh gridMesh;
        float gridRadius = 0.f; // tightRadius the grid mesh was built for
        float gridUnit = 0.f;   // unitScale the grid mesh was built for
        void buildGrid();
        void updateIsovistJob(bool blocking = false);
        void runIsovistJob();
        uint64_t nextIsovistId = 1;
        std::unique_ptr<IsovistJob> isovistJob;
        // draw() sort cache: reused while the camera's depth row is unchanged
        std::unique_ptr<ofxSplatIsosPool> drawPool;
        std::vector<unsigned int> drawIndices;
        std::vector<int32_t> drawDepth;
        float drawKey[3] = { 0.f, 0.f, 0.f };
        bool drawKeyValid = false;
        std::unique_ptr<ofxSplatIsosPool> isovistPool;
        std::shared_ptr<ofxSplatIsosIsovistWorker> isovistWorker;
        Isovist finishedIsovist;
        bool hasFinishedIsovist = false;
        bool isovistSync = false;
        int pendingIsovistRes = 0;
        ofShader distShader;
                std::shared_ptr<ofxSplatIsosLoader> loader;
                std::atomic<bool> parsed{false};
                std::atomic<bool> loadFailed{false};
                std::string loadError;          // set by the loader thread before parsed / loadFailed become true
                void startLoad(const std::string & path);
                bool loaded = false;
                std::vector<uint16_t> loadedSh;  // SH rest as half floats
                                std::vector<float> loadedData;
                bool uploadModel();             // main thread: uploads the per-splat records to the GPU (false if they do not fit)
                void releaseSplatGpu();
                std::vector<float> sortDepth;
                std::vector<uint16_t> sortBucket;
                std::vector<uint32_t> sortCounts;
                std::vector<unsigned int> sortOrder;
                float sortDirX = 0.f, sortDirY = 0.f, sortDirZ = 0.f;
                bool sortValid = false;
                std::vector<unsigned int> sortWork;   // written by the sort thread, swapped into sortOrder on the main thread
                std::thread sortThread;
                std::atomic<bool> sortBusy{ false };
                std::atomic<bool> sortReady{ false };
                bool sortDirty = false;               // sortOrder changed since it was last uploaded
                bool mainOrderOnVbo = false;          // the order VBO still holds sortOrder (the isovist draw overwrites it)
                void sortSplats(float dx, float dy, float dz); // runs on sortThread
                void stopSort();
                void renderSplats();
                ofFbo splatCache;
                ofMatrix4x4 splatCacheView, splatCacheProj;
                size_t splatCacheCount = 0;
                const void * splatCacheData = nullptr;
                bool splatCacheValid = false;
                void drawSplats(ofShader & s, const unsigned int * order, size_t count, bool reuseOrderVbo = false);
                GLuint splatShTex = 0, splatShBuf = 0, splatDataTex = 0, splatDataBuf = 0, splatOrderVbo = 0, splatVao = 0;
        ofFbo distFbo;
        int isovistRes = 256;
                        GLuint isovistPbo[2] = { 0, 0 };
                        size_t isovistPboBytes = 0;
                        void releaseIsovistPbos();
                std::vector<glm::vec3> isovistDirs;   // per-pixel ray direction on a cube face (face space)
                std::vector<float> isovistSolidAngle; // per-pixel solid angle
                void buildIsovistLUT(int res);
        float isovistPlaneHeight = 0.5f;
        bool isovistTimerOn = false;
        float isovistInterval = 5.f;
        float lastIsovistTime = 0.f;

};
#endif /* splat_h */
