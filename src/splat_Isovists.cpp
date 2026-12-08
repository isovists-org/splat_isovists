// Isovist-specific code for the ofxSplatIsos class: origins, GPU cubemap render, CPU hit processing, 2D plane and drawing.
// The class (and the Isovist / IsovistJob types) is declared in the ofxSplatIsos addon header.
#include "ofxSplatIsos/ofxSplatIsos.h"
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <thread>

static const std::string shaderPath("shaders/");
static const int kPlaneBins = 360; // angular bins of the 2D isovist plane (1 degree each)
static const int kPlaneSpikeBins = 6; // a run of max-radius-only bins up to this wide, between nearer bins, is treated as a spike and removed
namespace {
    void fillPlaneMesh(ofMesh & plane, const glm::vec3 & po, const glm::vec3 & U, const glm::vec3 & V, std::vector<float> best, float maxDist);
}

//--------------------------------------------------------------
glm::vec3 ofxSplatIsos::randomIsovistOrigin(){
    const float scaler = 300.f;
    if (vertices.empty()) return glm::vec3(0.f);

    // pick a random reasonably opaque splat so the viewpoint sits inside the scanned space
    for (int tries = 0; tries < 100; tries++) {
        const auto & v = vertices[(size_t)ofRandom((float)vertices.size())];
        if (v.opacity > 0.5f) return glm::vec3(v.x, v.y, v.z) * scaler;
    }
    const auto & v = vertices[(size_t)ofRandom((float)vertices.size())];
    return glm::vec3(v.x, v.y, v.z) * scaler;
}

//--------------------------------------------------------------
void ofxSplatIsos::startIsovistTimer(float intervalSeconds){
    isovistInterval = intervalSeconds;
    isovistTimerOn = true;
    lastIsovistTime = ofGetElapsedTimef() - intervalSeconds;
}

//--------------------------------------------------------------
void ofxSplatIsos::stopIsovistTimer(){
    isovistTimerOn = false;
}

//--------------------------------------------------------------
static void replaceFirst(std::string & s, const std::string & from, const std::string & to){
	size_t p = s.find(from);
	if (p != std::string::npos) s.replace(p, from.size(), to);
}

//--------------------------------------------------------------
void ofxSplatIsos::setupIsovist(int res){
	isovistRes = res;

	ofFbo::Settings fs;
	fs.width = res;
	fs.height = res;
	fs.internalformat = GL_RGBA32F;
	fs.useDepth = false;
	fs.minFilter = GL_NEAREST;
	fs.maxFilter = GL_NEAREST;
	distFbo.allocate(fs);

	// reuse the splat vertex shader
	std::string vs = ofBufferFromFile(shaderPath + "vert.glsl").getText();
	replaceFirst(vs, "void main", "out float vDist;\nvoid main");
	replaceFirst(vs, "vPosition = position.xy;", "vPosition = position.xy;\n    vDist = length(cam.xyz);");
		// the distance pass never uses colour, so skip the spherical-harmonics evaluation
		replaceFirst(vs, "compute_color_from_sh(vec3(x,y,z), vec3(cam.x, cam.y, cam.z))", "vec3(1.0)");

	const std::string fsrc = R"(#version 150
in vec4 vColor;
in vec2 vPosition;
in float vDist;
out vec4 outColor;
void main () {
	float A = -dot(vPosition, vPosition);
	if (A < -4.0) discard;
	float B = exp(A) * vColor.a;
	outColor = vec4(B * vDist, B, 0.0, B);
}
)";

	distShader.setupShaderFromSource(GL_VERTEX_SHADER, vs);
	distShader.setupShaderFromSource(GL_FRAGMENT_SHADER, fsrc);
	distShader.bindDefaults();
	distShader.linkProgram();
	buildIsovistLUT(res);
}

//--------------------------------------------------------------
bool ofxSplatIsos::requestIsovist(glm::vec3 origin){
    if (!loaded || vertices.empty() || isovistJob) return false;
    if (!distFbo.isAllocated()) setupIsovist(isovistRes);
    if (boundingRadius <= 0.f) computeBoundingSphere();

    const int res = isovistRes;
    if (isovistDirs.size() != (size_t)res * res) buildIsovistLUT(res);

    // pixel buffers are kept between isovists and only recreated when the resolution changes
    const size_t bytes = (size_t)res * res * 2 * sizeof(float);
    if (isovistPbo[0] == 0 || isovistPboBytes != bytes) {
        releaseIsovistPbos();
        glGenBuffers(2, isovistPbo);
        for (int i = 0; i < 2; i++) {
            glBindBuffer(GL_PIXEL_PACK_BUFFER, isovistPbo[i]);
            glBufferData(GL_PIXEL_PACK_BUFFER, bytes, nullptr, GL_STREAM_READ);
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        isovistPboBytes = bytes;
    }

    // snapshot every setting the worker needs so later changes only affect the next isovist
    auto job = std::make_unique<IsovistJob>();
    job->origin = origin;
    job->res = res;
    job->n = vertices.size();
    job->scaler = 300.f;
    job->maxDist = maxDistanceScale > 0.f ? tightRadius * maxDistanceScale : std::numeric_limits<float>::max();
    job->minOpacity = minSplatOpacity;
    job->points = buildPointMeshes;
    job->ua = isovistUpAxis;
    job->ax = (job->ua + 1) % 3;
    job->bx = (job->ua + 2) % 3;
    const float lo = modelMin[job->ua];
    const float hi = modelMax[job->ua];
    job->planeH = lo + isovistPlaneHeight * (hi - lo);
    job->halfSlab = 0.5f * isovistSlabThickness * (hi - lo);

    // 2D plane frame. Untilted, N is the up axis and U, V are the next two axes (same convention as ax / bx, so results
    // match the old axis-aligned code for xy, yz and xz). The plane passes through the origin lifted to the plane height.
    // A tilt rotates N and V about U; any other orientation only needs different N / U / V here, nothing downstream changes.
    {
        glm::vec3 N(0.f), U(0.f), V(0.f);
        N[job->ua] = 1.f;
        U[job->ax] = 1.f;
        V[job->bx] = 1.f;
        const float tilt = glm::radians(isovistPlaneTiltDeg);
        const float ct = std::cos(tilt), st = std::sin(tilt);
        job->planeN = ct * N - st * V;
        job->planeV = ct * V + st * N;
        job->planeU = U;
        job->planeOrigin = origin;
        job->planeOrigin[job->ua] = job->planeH;
    }
    job->t0 = std::chrono::steady_clock::now();

    isovistJob = std::move(job);
    if (isovistSync) return true;
    isovistWorker = std::make_shared<ofxSplatIsosIsovistWorker>();
    isovistWorker->owner = this;
    isovistWorker->startThread();
    return true;
}

//--------------------------------------------------------------
ofxSplatIsos::Isovist ofxSplatIsos::computeIsovist(glm::vec3 origin){
    Isovist out;
    isovistSync = true;
    if (requestIsovist(origin)) {
        runIsovistJob();
        updateIsovistJob();
        popIsovist(out);
    }
    isovistSync = false;
    return out;
}

//--------------------------------------------------------------
bool ofxSplatIsos::popIsovist(Isovist & out){
    if (!hasFinishedIsovist) return false;
    out = std::move(finishedIsovist);
    finishedIsovist = Isovist();
    hasFinishedIsovist = false;
    return true;
}

//--------------------------------------------------------------
void ofxSplatIsosIsovistWorker::threadedFunction(){
    owner->runIsovistJob();
}

//--------------------------------------------------------------
// main thread, once per frame (ofxSplatIsos::update calls this): does the GL work for the running job.
// Up to two cube faces are in flight at once (one per readback buffer). A face is submitted as soon as the worker has
// culled it, and read back once its GPU fence has signalled, so this only waits when blocking is true.
void ofxSplatIsos::updateIsovistJob(bool blocking){
    if (!isovistJob) return;
    IsovistJob & J = *isovistJob;
    const int res = J.res;
    auto msSince = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count();
    };

    // submit culled faces while a readback buffer is free
    while (J.renderedFaces < 6 && J.renderedFaces - J.readFaces < 2
           && J.culledFaces.load(std::memory_order_acquire) > J.renderedFaces) {
        const int f = J.renderedFaces;
        const glm::mat4 proj = glm::perspective(glm::radians(90.f), 1.f, 0.1f, 100000.f);
        const glm::vec3 dirs[6] = { {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1} };
        const glm::vec3 ups[6]  = { {0,1,0}, {0,1,0},  {0,0,1}, {0,0,1},  {0,1,0}, {0,1,0} };
        const glm::mat4 view = glm::lookAt(J.origin, J.origin + dirs[f], ups[f]);
        const std::vector<unsigned int> & indices = J.faceIndices[f];

        const auto tSubmit = std::chrono::steady_clock::now();
        glGenQueries(1, &J.queries[f]);
        distFbo.begin();
        glBeginQuery(GL_TIME_ELAPSED, J.queries[f]);
        ofClear(0, 0, 0, 0);
        ofDisableDepthTest();
        glBlendFuncSeparate(GL_ONE_MINUS_DST_ALPHA, GL_ONE, GL_ONE_MINUS_DST_ALPHA, GL_ONE);
        glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);

        distShader.begin();
        distShader.setUniformMatrix4f("view", view);
        distShader.setUniformMatrix4f("projection", proj);
        distShader.setUniform2f("viewport", res, res);
        distShader.setUniform2f("focal", res / 2.f, res / 2.f);
        distShader.setUniform3f("cam_pos", J.origin);
        distShader.setUniform1f("time", ofGetElapsedTimef());
        if (!indices.empty()) drawSplats(distShader, indices.data(), indices.size());
        distShader.end();
        glEndQuery(GL_TIME_ELAPSED);

        glBindBuffer(GL_PIXEL_PACK_BUFFER, isovistPbo[f % 2]);
        glReadPixels(0, 0, res, res, GL_RG, GL_FLOAT, nullptr);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        distFbo.end();
        J.fences[f] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush(); // make sure the GPU starts on this face now rather than at the end of the frame

        if (f == 0) J.timings.gpuStartMs = msSince(J.t0);
        J.timings.submitMs += msSince(tSubmit);
        J.renderedFaces++;
        std::vector<unsigned int>().swap(J.faceIndices[f]);
    }

    // read back finished faces, oldest first
    bool waited = false;
    while (J.readFaces < J.renderedFaces) {
        const int f = J.readFaces;
        const auto tMap = std::chrono::steady_clock::now();
        const GLuint64 timeoutNs = (blocking && !waited) ? 1000000000ull : 0ull;
        const GLenum status = glClientWaitSync(J.fences[f], GL_SYNC_FLUSH_COMMANDS_BIT, timeoutNs);
        if (status != GL_ALREADY_SIGNALED && status != GL_CONDITION_SATISFIED) break; // not ready yet
        waited = true;

        const size_t count = (size_t)res * res * 2;
        glBindBuffer(GL_PIXEL_PACK_BUFFER, isovistPbo[f % 2]);
        const float * mapped = (const float *)glMapBuffer(GL_PIXEL_PACK_BUFFER, GL_READ_ONLY);
        if (mapped) {
            J.faceData[f].assign(mapped, mapped + count);
            glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
        } else {
            J.faceData[f].assign(count, 0.f);
        }
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        glDeleteSync(J.fences[f]);
        J.fences[f] = nullptr;
        J.timings.readbackMs += msSince(tMap);

        if (J.queries[f]) {
            GLuint64 ns = 0;
            glGetQueryObjectui64v(J.queries[f], GL_QUERY_RESULT, &ns);
            J.timings.gpuMs += (float)(ns / 1.0e6);
            glDeleteQueries(1, &J.queries[f]);
            J.queries[f] = 0;
        }
        J.readFaces++;
        J.suppliedFaces.fetch_add(1, std::memory_order_release);
    }

    if (J.done.load(std::memory_order_acquire)) {
        if (isovistWorker) isovistWorker->waitForThread(false);
        finishedIsovist = std::move(J.result);
        finishedIsovist.id = nextIsovistId++;
        finishedIsovist.timings = J.timings;
        finishedIsovist.calcMs = msSince(J.t0);
        hasFinishedIsovist = true;
        //printIsovistReport(finishedIsovist);
        isovistJob.reset();

        if (pendingIsovistRes > 0) {
            const int r = pendingIsovistRes;
            pendingIsovistRes = 0;
            setIsovistResolution(r);
        }
    }
}

//--------------------------------------------------------------
// worker thread (or the main thread for computeIsovist): no GL calls.
// Stages: parallel counting sort -> cull face 0 (so the GPU can start) -> cull faces 1-5 -> turn each readback into points and metrics.
void ofxSplatIsos::runIsovistJob(){
    IsovistJob & J = *isovistJob;
    const int res = J.res;
    const size_t n = J.n;
    const float scaler = J.scaler;
    const glm::vec3 origin = J.origin;
    const glm::vec3 dirs[6] = { {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1} };
    const glm::vec3 ups[6]  = { {0,1,0}, {0,1,0},  {0,0,1}, {0,0,1},  {0,1,0}, {0,1,0} };

    auto msSince = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t).count();
    };

    // persistent pool shared by the sort, the culling and the pixel loop
    if (!isovistPool) isovistPool = std::make_unique<ofxSplatIsosPool>(std::max(1, (int)std::thread::hardware_concurrency() - 1));
    ofxSplatIsosPool & pool = *isovistPool;
    const int CT = pool.size();

    // ---- sort: distance from the origin does not change with face rotation, so sort the splats once ----
    // three parallel passes over contiguous chunks of the splats: distances, per-chunk histograms, scatter
    const auto tSort = std::chrono::steady_clock::now();
    J.pos.resize(n); // splat position relative to the origin
    std::vector<float> dist(n);
    std::vector<float> chunkMax(CT, 0.f);
    pool.run(CT, [&](int t) {
        const size_t b = n * t / CT, e = n * (t + 1) / CT;
        float mx = 0.f;
        // distance cull: a splat whose whole extent lies beyond the max distance cannot give a hit inside it, so it is dropped
        // like a low-opacity splat (never sorted, culled per face or drawn). The splat's own radius is allowed for, plus a 2% margin.
        const bool cullFar = J.maxDist != std::numeric_limits<float>::max();
        const float farLimit = J.maxDist * 1.02f;
        for (size_t i = b; i < e; i++) {
            const VertexData & v = vertices[i];
            const glm::vec3 d = glm::vec3(v.x, v.y, v.z) * scaler - origin;
            J.pos[i] = d;
            if (v.opacity < J.minOpacity) { dist[i] = -1.f; continue; }
            dist[i] = glm::length(d);
            if (cullFar && dist[i] - v.extent * scaler > farLimit) { dist[i] = -1.f; continue; }
            mx = std::max(mx, dist[i]);
        }
        chunkMax[t] = mx;
    });
    float maxD = 0.f;
    for (float c : chunkMax) maxD = std::max(maxD, c);

    const int bins = 256 * 256;
    const float inv = maxD > 0.f ? (bins - 1) / maxD : 0.f;
    std::vector<uint32_t> counts((size_t)CT * bins, 0);
    pool.run(CT, [&](int t) {
        const size_t b = n * t / CT, e = n * (t + 1) / CT;
        uint32_t * c = &counts[(size_t)t * bins];
        for (size_t i = b; i < e; i++) {
            if (dist[i] < 0.f) continue;
            c[(int)(dist[i] * inv)]++;
        }
    });
    // turn the counts into start offsets; bin-major with chunks in order, so equal distances keep their original order
    size_t valid = 0;
    for (int b = 0; b < bins; b++) {
        for (int t = 0; t < CT; t++) {
            uint32_t & c = counts[(size_t)t * bins + b];
            const uint32_t cnt = c;
            c = (uint32_t)valid;
            valid += cnt;
        }
    }
    J.sorted.resize(valid);
    J.sortedRel.resize(valid);
    pool.run(CT, [&](int t) {
        const size_t b = n * t / CT, e = n * (t + 1) / CT;
        uint32_t * c = &counts[(size_t)t * bins];
        for (size_t i = b; i < e; i++) {
            if (dist[i] < 0.f) continue;
            const uint32_t dst = c[(int)(dist[i] * inv)]++;
            J.sorted[dst] = (uint32_t)i;
            J.sortedRel[dst] = J.pos[i]; // kept in sorted order so culling reads memory sequentially
        }
    });
    J.timings.sortMs = msSince(tSort);

    // ---- cull: nearest-first index list per face ----
    // Face 0 is culled and published on its own so the GPU can start on it while faces 1-5 are still being culled.
    // Cube faces are axis aligned, so visibility only needs the offset from the origin: the depth is +-d[k] and the
    // two screen axes are the other two components.
    const size_t m = J.sorted.size();
    auto cullFaces = [&](int f0, int f1) {
        const auto tCull = std::chrono::steady_clock::now();
        std::vector<std::vector<unsigned int>> parts((size_t)CT * 6);
        pool.run(CT, [&](int t) {
            const size_t b = m * t / CT, e = m * (t + 1) / CT;
            std::vector<unsigned int> * out = &parts[(size_t)t * 6];
            for (int f = f0; f < f1; f++) out[f].reserve((e - b) / 2);
            for (size_t s = b; s < e; s++) {
                const glm::vec3 & d = J.sortedRel[s];
                const unsigned int splatIndex = J.sorted[s];
                for (int k = 0; k < 3; k++) {
                    const float a = std::fabs(d[(k + 1) % 3]);
                    const float c = std::fabs(d[(k + 2) % 3]);
                    for (int sgn = 0; sgn < 2; sgn++) {
                        const int f = k * 2 + sgn;
                        if (f < f0 || f >= f1) continue;
                        const float w = sgn ? -d[k] : d[k];
                        if (w <= 0.1f) continue;
                        const float clip = 1.2f * w;
                        if (a > clip || c > clip) continue;
                        std::vector<unsigned int> & o = out[f];
                        o.push_back(splatIndex);
                    }
                }
            }
        });
        // join the chunks in order (keeps the nearest-first order) and publish each face as soon as it is ready
        for (int f = f0; f < f1; f++) {
            size_t total = 0;
            for (int t = 0; t < CT; t++) total += parts[(size_t)t * 6 + f].size();
            std::vector<unsigned int> & indices = J.faceIndices[f];
            indices.reserve(total);
            for (int t = 0; t < CT; t++) {
                const auto & p = parts[(size_t)t * 6 + f];
                indices.insert(indices.end(), p.begin(), p.end());
            }
            J.culledFaces.store(f + 1, std::memory_order_release);
        }
        J.timings.cullMs += msSince(tCull);
    };

    cullFaces(0, 1);
    if (isovistSync) updateIsovistJob(); // main thread: get face 0 onto the GPU before culling the rest
    cullFaces(1, 6);
    if (isovistSync) updateIsovistJob(); // ...and face 1

    const ofFloatColor kindCols[2] = {
        ofFloatColor(1.f, 1.f, 0.f, 0.8f),   // model: yellow
        ofFloatColor(1.f, 1.f, 0.f, 0.5f)    // max distance: yellow, 50% opacity
    };

    struct Local {
        std::vector<glm::vec3> pv[2];
        std::vector<ofFloatColor> pc[2];
        double volume = 0, sumR = 0;
        float minR = std::numeric_limits<float>::max(), maxR = 0;
        size_t hits = 0, maxHits = 0;
        // nearest hit distance per angular bin of the 2D plane, filled during the pixel loop (merged with min afterwards)
        std::vector<float> planeBest = std::vector<float>(kPlaneBins, std::numeric_limits<float>::max());
        // radial line vertices ((origin, hit) pairs) for a subset of the hits; kindCount picks that subset per thread
        std::vector<glm::vec3> rv[2];
        size_t kindCount[2] = {0, 0};
    };

    // radials: model hits get a line to every second point (magenta); max-distance hits every tenth (white-cyan, 10% opacity)
    const ofFloatColor radialColors[2] = { ofFloatColor(1.f, 0.f, 1.f, 0.35f), ofFloatColor(0.8f, 1.f, 1.f, 0.1f) };
    const size_t radialStep[2] = { 2, 10 };
    const float radialOriginAlpha = 0.f; // alpha at the origin end of each radial (0 = fully faded)

    const int T = std::max(1, std::min((int)std::thread::hardware_concurrency(), res));
    std::vector<Local> locals(T);
    for (auto & L : locals) {
        const size_t est = (size_t)res * res * 6 / T;
        for (int k = 0; k < 2; k++) {
            if (J.points) {
                L.pv[k].reserve(k == 0 ? est : est / 4);
                L.pc[k].reserve(k == 0 ? est : est / 4);
            }
        }
    }

    auto processRows = [&](const float * data, const glm::mat3 & invRot, int rowBegin, int rowEnd, Local & L) {
        for (int py = rowBegin; py < rowEnd; py++) {
            for (int px = 0; px < res; px++) {
                const size_t pi = (size_t)py * res + px;
                const float * c = data + pi * 2;
                const float alpha = c[1];
                const glm::vec3 dw = invRot * isovistDirs[pi];

                // a ray that hits the model gives a model hit; a ray that misses it (or hits beyond the max distance)
                // gives a max-distance hit, unless the max distance is disabled
                const bool maxEnabled = J.maxDist != std::numeric_limits<float>::max();
                float d = J.maxDist;
                int kind = 1;
                if (alpha >= 0.5f) {
                    d = c[0] / alpha;
                    kind = 0;
                }
                if (d > J.maxDist) {
                    d = J.maxDist;
                    kind = 1;
                }
                if (kind == 1 && !maxEnabled) continue; // a miss with no max distance gives no point

                L.volume += (double)d * d * d * isovistSolidAngle[pi] / 3.0;
                L.sumR += d;
                L.minR = std::min(L.minR, d);
                L.maxR = std::max(L.maxR, d);
                L.hits++;
                if (kind == 1) L.maxHits++;

                // 2D plane, gathered here so the hit points need not be revisited later. Express the hit point in the plane
                // frame: h = height above the plane, (da, db) = position in the plane. The cheap height test runs first so most
                // points are rejected before any sqrt / atan2.
                {
                    const glm::vec3 q = (origin - J.planeOrigin) + dw * d;
                    const float h = glm::dot(q, J.planeN);
                    const float da = glm::dot(q, J.planeU);
                    const float db = glm::dot(q, J.planeV);
                    const float dh = std::sqrt(da * da + db * db);
                    // slab widens with distance (about +-1 degree, one bin) so far walls keep as many points as near ones
                    const float tol = std::max(J.halfSlab, dh * 0.0175f);
                    if (std::fabs(h) <= tol) {
                        const float ang = std::atan2(db, da);
                        int bi = (int)((ang + PI) / TWO_PI * kPlaneBins);
                        bi = std::max(0, std::min(bi, kPlaneBins - 1));
                        float pd = dh;
                        // a max hit off the plane lies on a smaller circle of the sphere: use the full max distance in the plane
                        if (kind == 1 && maxEnabled && pd > 0.f) pd = J.maxDist;
                        L.planeBest[bi] = std::min(L.planeBest[bi], pd);
                    }
                }
                if (J.points) {
                    const glm::vec3 hitPt = origin + dw * d;
                    L.pv[kind].push_back(hitPt);
                    L.pc[kind].push_back(kindCols[kind]);
                    // radial built from the same point, so the points never need to be copied or revisited
                    if (L.kindCount[kind]++ % radialStep[kind] == 0) {
                        L.rv[kind].push_back(origin);
                        L.rv[kind].push_back(hitPt);
                    }
                }
            }
        }
    };

    for (int f = 0; f < 6; f++) {
        // wait for the main thread to render and read back this face
        while (J.suppliedFaces.load(std::memory_order_acquire) <= f) {
            if (isovistSync) updateIsovistJob(true);
            else if (isovistWorker && !isovistWorker->isThreadRunning()) return;
            else std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const glm::mat4 view = glm::lookAt(origin, origin + dirs[f], ups[f]);
        const glm::mat3 invRot = glm::inverse(glm::mat3(view));
        const float * data = J.faceData[f].data();

        // keep the GPU busy with the next face while the CPU works on this one
        if (isovistSync) updateIsovistJob();
        const auto tPix = std::chrono::steady_clock::now();
        pool.run(T, [&](int t) {
            processRows(data, invRot, res * t / T, res * (t + 1) / T, locals[t]);
        });
        J.timings.pixelMs += msSince(tPix);
        std::vector<float>().swap(J.faceData[f]);
    }

    // merge the per-thread results
    const auto tMerge = std::chrono::steady_clock::now();
    Isovist & iso = J.result;
    iso.origin = origin;
    iso.planeHeight = J.planeH;
    iso.planeHalfSlab = J.halfSlab;
    iso.planeU = J.planeU;
    iso.planeV = J.planeV;
    iso.maxDist = J.maxDist;
    ofMesh * pointMeshes[2] = { &iso.modelMesh, &iso.maxMesh };
    ofMesh * radialMeshes[2] = { &iso.modelRadialMesh, &iso.maxRadialMesh };
    for (int k = 0; k < 2; k++) {
        pointMeshes[k]->clear();
        pointMeshes[k]->setMode(OF_PRIMITIVE_POINTS);
        radialMeshes[k]->clear();
        radialMeshes[k]->setMode(OF_PRIMITIVE_LINES);
    }

    double volume = 0, sumR = 0;
    float minR = std::numeric_limits<float>::max(), maxR = 0;
    size_t hits = 0, maxHitCount = 0;
    std::vector<float> planeBest(kPlaneBins, std::numeric_limits<float>::max());
    for (const auto & L : locals) {
        for (int k = 0; k < 2; k++) {
            pointMeshes[k]->addVertices(L.pv[k]);
            pointMeshes[k]->addColors(L.pc[k]);
            radialMeshes[k]->addVertices(L.rv[k]);
        }
        for (int b = 0; b < kPlaneBins; b++) planeBest[b] = std::min(planeBest[b], L.planeBest[b]); // nearest per bin is order independent
        volume += L.volume;
        sumR += L.sumR;
        minR = std::min(minR, L.minR);
        maxR = std::max(maxR, L.maxR);
        hits += L.hits;
        maxHitCount += L.maxHits;
    }

    auto & met = iso.metrics;
    met.volume = (float)volume;
    met.meanRadius = hits ? (float)(sumR / hits) : 0.f;
    met.minRadius = hits ? minR : 0.f;
    met.maxRadius = maxR;
    met.modelHits = hits - maxHitCount;
    met.maxHits = maxHitCount;

    // 2D plane mesh from the merged bins (cheap: 360 bins)
    const auto tPlane = std::chrono::steady_clock::now();
    fillPlaneMesh(iso.planeMesh, J.planeOrigin, J.planeU, J.planeV, planeBest, J.maxDist);
    J.timings.planeMs = msSince(tPlane);

    // radial colours: each line is an (origin, hit) vertex pair, so the origin end is made transparent and the hit end keeps the
    // full per-kind alpha. The GPU interpolates along the line, which stops the dense fan saturating around the origin.
    for (int k = 0; k < 2; k++) {
        const size_t nv = radialMeshes[k]->getNumVertices();
        std::vector<ofFloatColor> cols(nv, radialColors[k]);
        ofFloatColor originEnd = radialColors[k];
        originEnd.a = radialOriginAlpha;
        for (size_t i = 0; i < nv; i += 2) cols[i] = originEnd; // even index = origin end
        radialMeshes[k]->addColors(cols);
    }

    J.timings.mergeMs = msSince(tMerge);
    J.done.store(true, std::memory_order_release);
}

//--------------------------------------------------------------
// 2D plane mesh.
namespace {
    // triangle fan
    // po = plane origin, U / V = in-plane axes; the angle of bin i is measured from U towards V
    void fillPlaneMesh(ofMesh & plane, const glm::vec3 & po, const glm::vec3 & U, const glm::vec3 & V, std::vector<float> best, float maxDist){
        plane.clear();
        plane.setMode(OF_PRIMITIVE_TRIANGLE_FAN);
        const int bins = (int)best.size();
        const float empty = std::numeric_limits<float>::max();

        // Spike filter. A bin that holds only max-distance hits comes from rays that slipped through a gap in a sparse wall, so a
        // short run of such bins with nearer bins on both sides is an error, not a real opening: clear it so it is refilled from
        // its neighbours below. Wide runs (a genuine opening) and cases with no max distance are left alone.
        if (maxDist != empty) {
            const float lim = maxDist * 0.999f;
            const std::vector<float> src = best;
            auto isMax = [&](int i) { const float v = src[(i % bins + bins) % bins]; return v != empty && v >= lim; };
            for (int i = 0; i < bins; i++) {
                if (!isMax(i) || isMax(i - 1)) continue; // only start at the beginning of a run
                int len = 0;
                while (len < bins && isMax(i + len)) len++;
                if (len >= bins) break;                 // every bin is max: nothing nearer to compare with
                if (len <= kPlaneSpikeBins) for (int k = 0; k < len; k++) best[(i + k) % bins] = empty;
            }
        }

        std::vector<float> r = best;
        bool any = false;
        for (float b : best) if (b != empty) { any = true; break; }
        if (!any) return;
        for (int i = 0; i < bins; i++) {
            if (best[i] != empty) continue;
            for (int k = 1; k <= bins / 2; k++) {
                const float a = best[(i + k) % bins];
                const float b = best[(i - k + bins) % bins];
                if (a != empty) { r[i] = a; break; }
                if (b != empty) { r[i] = b; break; }
            }
        }
        // drop single-bin spikes (a lone stray point sticking out or in): each radius becomes the median of itself and its two neighbours
        {
            const std::vector<float> src = r;
            for (int i = 0; i < bins; i++) {
                const float a = src[(i - 1 + bins) % bins], b = src[i], c = src[(i + 1) % bins];
                r[i] = std::max(std::min(a, b), std::min(std::max(a, b), c));
            }
        }
        plane.addVertex(po);
        for (int i = 0; i <= bins; i++) {
            const float ang = -PI + ((i % bins) + 0.5f) / bins * TWO_PI;
            glm::vec3 p = po + U * (std::cos(ang) * r[i % bins]) + V * (std::sin(ang) * r[i % bins]);
            plane.addVertex(p);
        }
    }
}

//--------------------------------------------------------------
void ofxSplatIsos::releaseIsovistPbos(){
    if (isovistPbo[0] != 0) {
        glDeleteBuffers(2, isovistPbo);
        isovistPbo[0] = isovistPbo[1] = 0;
    }
    isovistPboBytes = 0;
}

//--------------------------------------------------------------
void ofxSplatIsos::buildIsovistLUT(int res){
    isovistDirs.resize((size_t)res * res);
    isovistSolidAngle.resize((size_t)res * res);
    for (int py = 0; py < res; py++) {
        for (int px = 0; px < res; px++) {
            const float nx = ((px + 0.5f) / res) * 2.f - 1.f;
            const float ny = ((py + 0.5f) / res) * 2.f - 1.f;
            const size_t pi = (size_t)py * res + px;
            isovistDirs[pi] = glm::normalize(glm::vec3(nx, ny, -1.f));
            // solid angle of this texel on a 90 degree cube face
            isovistSolidAngle[pi] = (4.f / ((float)res * res)) / std::pow(1.f + nx * nx + ny * ny, 1.5f);
        }
    }
}

//--------------------------------------------------------------
void ofxSplatIsos::setIsovistResolution(int res){
	res = std::max(32, std::min(res, 1024));
	if (isovistJob) { pendingIsovistRes = res; return; }
	if (!distFbo.isAllocated()) {
		isovistRes = res;
		return;
	}
	isovistRes = res;
	ofFbo::Settings fs;
	fs.width = res;
	fs.height = res;
	fs.internalformat = GL_RGBA32F;
	fs.useDepth = false;
	fs.minFilter = GL_NEAREST;
	fs.maxFilter = GL_NEAREST;
	distFbo.allocate(fs);
	buildIsovistLUT(res);
}

//--------------------------------------------------------------
// white cross lying in the plane spanned by U and V, centred on c (caller sets up the style)
static void drawOriginCross(const glm::vec3 & c, const glm::vec3 & U, const glm::vec3 & V, float arm, float lineWidth){
    ofMesh cross;
    cross.setMode(OF_PRIMITIVE_LINES);
    cross.addVertex(c - U * arm); cross.addVertex(c + U * arm);
    cross.addVertex(c - V * arm); cross.addVertex(c + V * arm);
    ofSetColor(255, 255, 255, 255);
    ofSetLineWidth(lineWidth);
    cross.draw();
}

//--------------------------------------------------------------
void ofxSplatIsos::drawIsovistPlane(const Isovist & iso){
	if (!showPlaneIsovist || iso.planeMesh.getNumVertices() == 0) return;
	// same style as the sample plane: translucent fill (alpha 70) with a solid 2 px outline
	const auto & v = iso.planeMesh.getVertices(); // [0] = origin, then the perimeter (last = first)
	ofMesh edge;
	edge.setMode(OF_PRIMITIVE_LINE_LOOP);
	for (size_t i = 1; i + 1 < v.size(); i++) edge.addVertex(v[i]);
	ofPushStyle();
	ofEnableAlphaBlending();
	ofDisableDepthTest();
	ofSetColor(0, 255, 255, 70);
	iso.planeMesh.draw();
	ofSetColor(0, 255, 255, 255);
	ofSetLineWidth(2.f * renderScale);
	edge.draw();

	// small cross at the origin projected onto the plane (planeMesh vertex 0), lying in the plane
	const float arm = tightRadius > 0.f ? tightRadius * 0.0375f : 15.f; // scales with the model so it stays visible (3.75% of its radius)
	drawOriginCross(v[0], iso.planeU, iso.planeV, arm, 3.f * renderScale);
	ofPopStyle();
}

//--------------------------------------------------------------
void ofxSplatIsos::printIsovistReport(const Isovist & iso){
	const float scaler = 300.f / unitScale; // shader units -> displayed units
	const auto & isovistMetrics = iso.metrics;
	ofLogNotice("ofxSplatIsos") << "isovist | origin " << ofToString(iso.origin / scaler, 2)
		<< " | volume " << isovistMetrics.volume / (scaler * scaler * scaler)
		<< " | radius mean " << isovistMetrics.meanRadius / scaler
		<< " min " << isovistMetrics.minRadius / scaler
		<< " max " << isovistMetrics.maxRadius / scaler
		<< " | model hits " << isovistMetrics.modelHits
		<< " max hits " << isovistMetrics.maxHits
		<< " | model points in mesh (drawn when shown) " << iso.modelMesh.getNumVertices()
		<< " max points in mesh " << iso.maxMesh.getNumVertices();
	const auto & t = iso.timings;
	ofLogNotice("ofxSplatIsos") << "isovist timing (ms) | total " << iso.calcMs
		<< " | sort " << t.sortMs << " | cull " << t.cullMs
		<< " | gpu draw " << t.gpuMs << " | cpu submit " << t.submitMs
		<< " | readback " << t.readbackMs << " | pixel loop " << t.pixelMs
		<< " | merge " << t.mergeMs << " | first face to GPU at " << t.gpuStartMs;
}

//--------------------------------------------------------------
void ofxSplatIsos::drawIsovist(const Isovist & iso){
	const float pointScale = std::sqrt(256.f / (float)std::max(isovistRes, 1)); // finer hit points as the resolution increases
	glPointSize(std::max(1.f, 2.f * pointScale * renderScale));
	drawIsovistPlane(iso);
	drawIsovistRadials(iso);
	glPointSize(std::max(1.f, 5.f * pointScale * renderScale)); // model hits are drawn 2.5 times as large as the max-distance hit points
	drawIsovistModelHits(iso);
	glPointSize(std::max(1.f, 2.f * pointScale * renderScale));
	drawIsovistMaxHits(iso);

	ofSetColor(255);
	ofDrawSphere(iso.origin, 2.5f); // white origin marker
}

//--------------------------------------------------------------
void ofxSplatIsos::drawIsovistMaxHits(const Isovist & iso){
	if (!showMaxHits) return;
	ofSetColor(255, 255, 0, 128);
	iso.maxMesh.draw();
}

//--------------------------------------------------------------
void ofxSplatIsos::drawIsovistModelHits(const Isovist & iso){
	if (!showModelHits) return;
	ofSetColor(255, 255, 0, 204);
	iso.modelMesh.draw();
}

//--------------------------------------------------------------
// radial lines are built with the isovist in runIsovistJob
void ofxSplatIsos::drawIsovistRadials(const Isovist & iso){
	if (!showRadials) return;
	// white cross at the main isovist origin (in the 2D plane's axes), half the size of the plane's cross
	ofPushStyle();
	ofDisableDepthTest();
	drawOriginCross(iso.origin, iso.planeU, iso.planeV, tightRadius > 0.f ? tightRadius * 0.01875f : 7.5f, 3.f * renderScale);
	ofPopStyle();
	ofSetColor(255, 0, 255, 89); iso.modelRadialMesh.draw();
	if (showMaxHits) { ofSetColor(255, 255, 255, 26); iso.maxRadialMesh.draw(); }
}
