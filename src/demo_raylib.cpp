#include "brute_force.hpp"
#include "math3d.hpp"
#include "octree.hpp"
#include "simulation.hpp"
#include "uniform_grid.hpp"

#include "raylib.h"
#include "raymath.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace octcol;

namespace {

enum class SolverKind {
    OctreeMode,
    Grid32Mode,
    Grid64Mode,
    BruteForceMode,
};

const char* solverName(SolverKind kind) {
    switch (kind) {
        case SolverKind::OctreeMode:
            return "3D Octree (cap=16, depth=7)";
        case SolverKind::Grid32Mode:
            return "Uniform 3D Grid (R=32)";
        case SolverKind::Grid64Mode:
            return "Uniform 3D Grid (R=64)";
        case SolverKind::BruteForceMode:
            return "Brute Force O(N^2)";
    }
    return "";
}

Color solverColor(SolverKind kind) {
    switch (kind) {
        case SolverKind::OctreeMode:
            return {90, 240, 160, 255};
        case SolverKind::Grid32Mode:
            return {255, 200, 80, 255};
        case SolverKind::Grid64Mode:
            return {110, 200, 255, 255};
        case SolverKind::BruteForceMode:
            return {255, 95, 95, 255};
    }
    return WHITE;
}

const char* kInstancedVS = R"(
#version 330
in vec3 vertexPosition;
in vec3 vertexNormal;
in mat4 instanceTransform;

uniform mat4 mvp;

out vec3 fragNormal;
out vec3 fragWorldPos;

void main()
{
    vec4 worldPos = instanceTransform * vec4(vertexPosition, 1.0);
    fragWorldPos = worldPos.xyz;
    fragNormal = normalize(mat3(instanceTransform) * vertexNormal);
    gl_Position = mvp * worldPos;
}
)";

const char* kInstancedFS = R"(
#version 330
in vec3 fragNormal;
in vec3 fragWorldPos;

uniform vec4 colDiffuse;

out vec4 finalColor;

void main()
{
    vec3 n = normalize(fragNormal);
    vec3 sunDir = normalize(vec3(0.55, 0.75, 0.40));
    float diff = max(dot(n, sunDir), 0.0);
    float backRim = max(dot(n, -sunDir), 0.0) * 0.18;
    vec3 lit = colDiffuse.rgb * (0.24 + 0.82 * diff + backRim);
    finalColor = vec4(lit, colDiffuse.a);
}
)";

struct PlayerShip {
    Vector3 position{0.0f, 35.0f, -240.0f};
    Vector3 velocity{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;    // radians, 0 points toward +Z
    float pitch = 0.0f;  // radians
    float radius = 7.5f;
    float impactTimer = 0.0f;
    int hullHits = 0;

    Vector3 forward() const {
        const float cp = std::cos(pitch);
        return {
            std::sin(yaw) * cp,
            std::sin(pitch),
            std::cos(yaw) * cp,
        };
    }

    Vector3 right() const {
        return {std::cos(yaw), 0.0f, -std::sin(yaw)};
    }
};

void resetShip(PlayerShip& ship, const SimulationScene& scene) {
    if (!scene.clusterHubs.empty()) {
        const Vec3& h = scene.clusterHubs[0];
        ship.position = {h.x, h.y + 25.0f, h.z - 165.0f};
    } else {
        ship.position = {0.0f, 20.0f, -260.0f};
    }
    ship.velocity = {0.0f, 0.0f, 0.0f};
    ship.yaw = 0.0f;
    ship.pitch = -0.08f;
    ship.impactTimer = 0.0f;
}

void updateShip(PlayerShip& ship, const AABB& worldBounds, float dt) {
    const float turnRate = 1.85f;
    const float pitchRate = 1.45f;

    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) {
        ship.yaw += turnRate * dt;
    }
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) {
        ship.yaw -= turnRate * dt;
    }
    if (IsKeyDown(KEY_UP)) {
        ship.pitch = std::clamp(ship.pitch + pitchRate * dt, -1.1f, 1.1f);
    }
    if (IsKeyDown(KEY_DOWN)) {
        ship.pitch = std::clamp(ship.pitch - pitchRate * dt, -1.1f, 1.1f);
    }

    const Vector3 fwd = ship.forward();
    const float thrust = (IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT)) ? 320.0f : 170.0f;

    if (IsKeyDown(KEY_W)) {
        ship.velocity = Vector3Add(ship.velocity, Vector3Scale(fwd, thrust * dt));
    }
    if (IsKeyDown(KEY_S)) {
        ship.velocity = Vector3Add(ship.velocity, Vector3Scale(fwd, -thrust * 0.7f * dt));
    }
    if (IsKeyDown(KEY_Q)) {
        ship.velocity.y += thrust * 0.65f * dt;
    }
    if (IsKeyDown(KEY_E)) {
        ship.velocity.y -= thrust * 0.65f * dt;
    }

    // Space drag for crisp arcade handling
    const float damping = std::exp(-1.8f * dt);
    ship.velocity = Vector3Scale(ship.velocity, damping);
    ship.position = Vector3Add(ship.position, Vector3Scale(ship.velocity, dt));

    const float pad = ship.radius + 5.0f;
    ship.position.x = std::clamp(ship.position.x, worldBounds.min.x + pad, worldBounds.max.x - pad);
    ship.position.y = std::clamp(ship.position.y, worldBounds.min.y + pad, worldBounds.max.y - pad);
    ship.position.z = std::clamp(ship.position.z, worldBounds.min.z + pad, worldBounds.max.z - pad);

    if (ship.impactTimer > 0.0f) {
        ship.impactTimer = std::max(0.0f, ship.impactTimer - dt);
    }
}

void drawShipModel(const PlayerShip& ship) {
    const Vector3 fwd = ship.forward();
    const Vector3 right = Vector3Normalize(ship.right());
    const Vector3 up = Vector3Normalize(Vector3CrossProduct(right, fwd));

    const Vector3 nose = Vector3Add(ship.position, Vector3Scale(fwd, 12.0f));
    const Vector3 tail = Vector3Add(ship.position, Vector3Scale(fwd, -8.0f));
    const Vector3 leftWing = Vector3Add(tail, Vector3Scale(right, -9.5f));
    const Vector3 rightWing = Vector3Add(tail, Vector3Scale(right, 9.5f));
    const Vector3 finTop = Vector3Add(tail, Vector3Scale(up, 5.0f));

    const Color hullColor = (ship.impactTimer > 0.0f) ? Color{255, 80, 80, 255} : Color{110, 210, 255, 255};
    const Color trimColor = (ship.impactTimer > 0.0f) ? YELLOW : WHITE;

    DrawCylinderEx(tail, nose, 3.0f, 0.3f, 8, hullColor);
    DrawTriangle3D(nose, leftWing, rightWing, hullColor);
    DrawTriangle3D(nose, rightWing, leftWing, Color{70, 150, 210, 255});
    DrawTriangle3D(nose, tail, finTop, trimColor);
    DrawTriangle3D(nose, finTop, tail, trimColor);

    if (IsKeyDown(KEY_W)) {
        const Vector3 exhaust = Vector3Add(tail, Vector3Scale(fwd, -5.0f));
        DrawCylinderEx(tail, exhaust, 2.0f, 0.2f, 6, ORANGE);
    }
}

void drawWireBox(const AABB& box, Color color) {
    const BoundingBox bb{
        {box.min.x, box.min.y, box.min.z},
        {box.max.x, box.max.y, box.max.z},
    };
    DrawBoundingBox(bb, color);
}

void drawOctreeOverlay(const Octree& octree) {
    static const Color kDepthColors[8] = {
        {80, 160, 255, 90},
        {80, 220, 220, 110},
        {90, 235, 150, 125},
        {170, 240, 100, 140},
        {255, 215, 80, 155},
        {255, 150, 70, 175},
        {255, 90, 120, 195},
        {255, 65, 210, 215},
    };

    const auto& nodes = octree.nodes();
    std::size_t drawn = 0;
    constexpr std::size_t kMaxBoxes = 1800;

    for (const OctreeNode& node : nodes) {
        if (!node.isLeaf() || node.entryCount == 0) {
            continue;
        }
        const std::size_t colorIdx = std::min<std::size_t>(node.depth, 7);
        drawWireBox(node.bounds, kDepthColors[colorIdx]);
        if (++drawn >= kMaxBoxes) {
            break;
        }
    }
}

void drawGridOverlay(const AABB& world, std::size_t resolution, const std::vector<Body>& bodies) {
    const Vec3 size = world.size();
    const float r = static_cast<float>(resolution);
    const Vec3 cell{size.x / r, size.y / r, size.z / r};

    // Draw occupied cells sampled from bodies so rendering stays responsive.
    const std::size_t maxDraw = 1200;
    const std::size_t step = std::max<std::size_t>(1, bodies.size() / maxDraw);
    const Color cellColor{255, 195, 70, 115};

    for (std::size_t i = 0; i < bodies.size(); i += step) {
        const Vec3& p = bodies[i].position;
        const int ix = std::clamp(static_cast<int>(std::floor((p.x - world.min.x) / cell.x)),
                                  0, static_cast<int>(resolution) - 1);
        const int iy = std::clamp(static_cast<int>(std::floor((p.y - world.min.y) / cell.y)),
                                  0, static_cast<int>(resolution) - 1);
        const int iz = std::clamp(static_cast<int>(std::floor((p.z - world.min.z) / cell.z)),
                                  0, static_cast<int>(resolution) - 1);

        const Vec3 bMin{
            world.min.x + ix * cell.x,
            world.min.y + iy * cell.y,
            world.min.z + iz * cell.z,
        };
        drawWireBox({bMin, bMin + cell}, cellColor);
    }
}

Matrix bodyToTransform(const Body& b) {
    // Fast scale + translation matrix (diagonal scale + column-3 translation)
    Matrix m = MatrixIdentity();
    m.m0 = b.radius;
    m.m5 = b.radius;
    m.m10 = b.radius;
    m.m12 = b.position.x;
    m.m13 = b.position.y;
    m.m14 = b.position.z;
    return m;
}

}  // namespace

int main() {
    constexpr int screenWidth = 1440;
    constexpr int screenHeight = 900;

    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(screenWidth, screenHeight, "CSC 212 - 3D Octree vs Uniform Grid Space Debris Demo");
    SetTargetFPS(0);  // Uncapped so broad-phase CPU speed differences show directly in FPS

    SimulationConfig simCfg;
    simCfg.bodyCount = 6000;
    simCfg.clusterCount = 4;
    simCfg.clusterStdDev = 26.0f;

    DistributionMode distMode = DistributionMode::Clustered;
    SolverKind solver = SolverKind::OctreeMode;

    SimulationScene scene = generateScene(simCfg, distMode);

    Octree octree(simCfg.worldBounds, OctreeConfig{16, 7});
    UniformGrid3D grid32(simCfg.worldBounds, {32});
    UniformGrid3D grid64(simCfg.worldBounds, {64});

    PlayerShip ship;
    resetShip(ship, scene);

    bool chaseCamera = true;
    bool showWireframes = true;
    bool highlightCollisions = true;
    bool paused = false;
    float orbitAngle = 0.0f;

    // Background starfield
    std::vector<Vector3> stars;
    {
        std::mt19937 rng(999);
        std::uniform_real_distribution<float> thetaDist(0.0f, 6.283185f);
        std::uniform_real_distribution<float> zDist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> rDist(1450.0f, 2400.0f);
        for (int i = 0; i < 700; ++i) {
            const float theta = thetaDist(rng);
            const float z = zDist(rng);
            const float s = std::sqrt(1.0f - z * z);
            const float rad = rDist(rng);
            stars.push_back({rad * s * std::cos(theta), rad * z, rad * s * std::sin(theta)});
        }
    }

    // Low-poly sphere mesh + instanced shader for 2-draw-call rendering of up to 25,000 rocks
    Mesh rockMesh = GenMeshSphere(1.0f, 5, 6);
    Shader instShader = LoadShaderFromMemory(kInstancedVS, kInstancedFS);
    instShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(instShader, "mvp");
    instShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocationAttrib(instShader, "instanceTransform");

    Material normalMat = LoadMaterialDefault();
    normalMat.shader = instShader;
    normalMat.maps[MATERIAL_MAP_DIFFUSE].color = {135, 165, 200, 255};

    Material collideMat = LoadMaterialDefault();
    collideMat.shader = instShader;
    collideMat.maps[MATERIAL_MAP_DIFFUSE].color = {255, 95, 60, 255};

    std::vector<Matrix> normalTransforms;
    std::vector<Matrix> collideTransforms;
    std::vector<uint8_t> collidingFlags;
    std::vector<CollisionPair> pairs;
    std::vector<uint32_t> shipNearby;

    Camera3D camera{};
    camera.up = {0.0f, 1.0f, 0.0f};
    camera.fovy = 55.0f;
    camera.projection = CAMERA_PERSPECTIVE;

    double buildMs = 0.0;
    double queryMs = 0.0;
    BroadPhaseStats stats{};

    while (!WindowShouldClose()) {
        const float dt = std::min(GetFrameTime(), 0.05f);

        // Controls
        if (IsKeyPressed(KEY_TAB)) {
            solver = static_cast<SolverKind>((static_cast<int>(solver) + 1) % 4);
        }
        if (IsKeyPressed(KEY_M)) {
            distMode = (distMode == DistributionMode::Clustered) ? DistributionMode::Uniform
                                                                 : DistributionMode::Clustered;
            scene = generateScene(simCfg, distMode);
            resetShip(ship, scene);
        }
        if (IsKeyPressed(KEY_V)) {
            showWireframes = !showWireframes;
        }
        if (IsKeyPressed(KEY_H)) {
            highlightCollisions = !highlightCollisions;
        }
        if (IsKeyPressed(KEY_F)) {
            chaseCamera = !chaseCamera;
        }
        if (IsKeyPressed(KEY_P)) {
            paused = !paused;
        }
        if (IsKeyPressed(KEY_R)) {
            scene = generateScene(simCfg, distMode);
            resetShip(ship, scene);
            ship.hullHits = 0;
        }

        const bool shiftHeld = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
        const std::size_t deltaCount = shiftHeld ? 2500 : 1000;
        if (IsKeyPressed(KEY_EQUAL) || IsKeyPressed(KEY_KP_ADD)) {
            simCfg.bodyCount = std::min<std::size_t>(25000, simCfg.bodyCount + deltaCount);
            scene = generateScene(simCfg, distMode);
        }
        if (IsKeyPressed(KEY_MINUS) || IsKeyPressed(KEY_KP_SUBTRACT)) {
            simCfg.bodyCount = (simCfg.bodyCount > 500 + deltaCount)
                                   ? (simCfg.bodyCount - deltaCount)
                                   : 500;
            scene = generateScene(simCfg, distMode);
        }

        // Simulation step
        if (!paused) {
            stepSimulation(scene, simCfg, dt);
        }
        updateShip(ship, simCfg.worldBounds, dt);

        // Broad-phase benchmarked live per frame
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        if (solver == SolverKind::OctreeMode) {
            octree.rebuild(scene.bodies);
        } else if (solver == SolverKind::Grid32Mode) {
            grid32.rebuild(scene.bodies);
        } else if (solver == SolverKind::Grid64Mode) {
            grid64.rebuild(scene.bodies);
        }
        const auto t1 = Clock::now();

        if (solver == SolverKind::OctreeMode) {
            octree.detectCollisions(scene.bodies, pairs, &stats);
        } else if (solver == SolverKind::Grid32Mode) {
            grid32.detectCollisions(scene.bodies, pairs, &stats);
        } else if (solver == SolverKind::Grid64Mode) {
            grid64.detectCollisions(scene.bodies, pairs, &stats);
        } else {
            BruteForceDetector::detectCollisions(scene.bodies, pairs, &stats);
        }
        const auto t2 = Clock::now();

        buildMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        queryMs = std::chrono::duration<double, std::milli>(t2 - t1).count();

        // Ship proximity & hull collision check
        const Vec3 shipPos{ship.position.x, ship.position.y, ship.position.z};
        const Vec3 radarExt{90.0f, 90.0f, 90.0f};
        const AABB radarBox{shipPos - radarExt, shipPos + radarExt};
        if (solver == SolverKind::OctreeMode) {
            octree.queryAABB(radarBox, scene.bodies, shipNearby);
        } else {
            shipNearby.clear();
            for (uint32_t i = 0; i < static_cast<uint32_t>(scene.bodies.size()); ++i) {
                if (scene.bodies[i].bounds().intersects(radarBox)) {
                    shipNearby.push_back(i);
                }
            }
        }

        bool hitThisFrame = false;
        for (uint32_t idx : shipNearby) {
            const Body& b = scene.bodies[idx];
            const float rSum = ship.radius + b.radius;
            const Vec3 diff = shipPos - b.position;
            const float dSq = diff.lengthSq();
            if (dSq <= rSum * rSum && dSq > 1e-6f) {
                const float d = std::sqrt(dSq);
                const Vec3 n = diff / d;
                ship.position = {
                    b.position.x + n.x * (rSum + 1.0f),
                    b.position.y + n.y * (rSum + 1.0f),
                    b.position.z + n.z * (rSum + 1.0f),
                };
                ship.velocity = {n.x * 65.0f, n.y * 65.0f, n.z * 65.0f};
                hitThisFrame = true;
                break;
            }
        }
        if (hitThisFrame && ship.impactTimer <= 0.0f) {
            ++ship.hullHits;
            ship.impactTimer = 0.35f;
        }

        // Partition asteroids into normal vs colliding instance matrices
        collidingFlags.assign(scene.bodies.size(), 0);
        if (highlightCollisions) {
            for (const CollisionPair& p : pairs) {
                if (p.a < collidingFlags.size()) collidingFlags[p.a] = 1;
                if (p.b < collidingFlags.size()) collidingFlags[p.b] = 1;
            }
        }

        normalTransforms.clear();
        collideTransforms.clear();
        normalTransforms.reserve(scene.bodies.size());
        for (std::size_t i = 0; i < scene.bodies.size(); ++i) {
            const Matrix m = bodyToTransform(scene.bodies[i]);
            if (collidingFlags[i]) {
                collideTransforms.push_back(m);
            } else {
                normalTransforms.push_back(m);
            }
        }

        // Camera update
        if (chaseCamera) {
            const Vector3 fwd = ship.forward();
            camera.position = Vector3Add(ship.position, Vector3Add(Vector3Scale(fwd, -48.0f), {0.0f, 15.0f, 0.0f}));
            camera.target = Vector3Add(ship.position, Vector3Scale(fwd, 55.0f));
        } else {
            orbitAngle += dt * 0.14f;
            camera.position = {std::cos(orbitAngle) * 1450.0f, 520.0f, std::sin(orbitAngle) * 1450.0f};
            camera.target = {0.0f, 0.0f, 0.0f};
        }

        // Render
        BeginDrawing();
        ClearBackground({7, 10, 20, 255});

        BeginMode3D(camera);

        for (const Vector3& s : stars) {
            DrawPoint3D(s, {180, 195, 225, 200});
        }

        if (!normalTransforms.empty()) {
            DrawMeshInstanced(rockMesh, normalMat, normalTransforms.data(),
                              static_cast<int>(normalTransforms.size()));
        }
        if (!collideTransforms.empty()) {
            DrawMeshInstanced(rockMesh, collideMat, collideTransforms.data(),
                              static_cast<int>(collideTransforms.size()));
        }

        drawShipModel(ship);

        if (showWireframes) {
            drawWireBox(simCfg.worldBounds, {60, 80, 120, 120});
            if (solver == SolverKind::OctreeMode) {
                drawOctreeOverlay(octree);
            } else if (solver == SolverKind::Grid32Mode) {
                drawGridOverlay(simCfg.worldBounds, 32, scene.bodies);
            } else if (solver == SolverKind::Grid64Mode) {
                drawGridOverlay(simCfg.worldBounds, 64, scene.bodies);
            }
        }

        if (ship.impactTimer > 0.0f) {
            DrawSphereWires(ship.position, ship.radius + 3.0f, 6, 8, RED);
        }

        EndMode3D();

        // HUD Panel
        DrawRectangle(14, 14, 470, 232, {10, 14, 26, 210});
        DrawRectangleLines(14, 14, 470, 232, {75, 110, 165, 220});

        const Color sCol = solverColor(solver);
        DrawText(TextFormat("Solver [TAB]: %s", solverName(solver)), 26, 24, 19, sCol);
        DrawText(TextFormat("FPS: %d  (Frame: %.2f ms)", GetFPS(), GetFrameTime() * 1000.0f),
                 26, 52, 20, (GetFPS() >= 55) ? GREEN : ((GetFPS() >= 30) ? GOLD : RED));

        DrawText(TextFormat("Mode [M]: %s   |   Asteroids [+/-]: %zu",
                            (distMode == DistributionMode::Clustered ? "Clustered (Orbit)" : "Uniform Scatter"),
                            simCfg.bodyCount),
                 26, 82, 16, RAYWHITE);

        DrawText(TextFormat("Broad-Phase: Build %.2f ms | Query %.2f ms | Total %.2f ms",
                            buildMs, queryMs, buildMs + queryMs),
                 26, 108, 16, SKYBLUE);

        DrawText(TextFormat("Memory: %.1f KB  |  Units: %zu  |  Active: %zu",
                            static_cast<double>(stats.memoryBytes) / 1024.0,
                            stats.structureUnits,
                            stats.activeUnits),
                 26, 134, 16, LIGHTGRAY);

        DrawText(TextFormat("Candidate Checks: %zu  |  Colliding Pairs: %zu",
                            stats.candidateChecks, pairs.size()),
                 26, 160, 16, ORANGE);

        DrawText(TextFormat("Camera [F]: %s  |  Radar Nearby: %zu  |  Hull Hits: %d",
                            chaseCamera ? "Chase Ship" : "Sector Orbit",
                            shipNearby.size(), ship.hullHits),
                 26, 186, 16, (ship.impactTimer > 0.0f) ? RED : Color{170, 220, 255, 255});

        DrawText(TextFormat("Wireframe [V]: %s  |  Highlights [H]: %s  |  Pause [P]",
                            showWireframes ? "ON" : "OFF",
                            highlightCollisions ? "ON" : "OFF"),
                 26, 212, 15, GRAY);

        // Controls footer
        const int h = GetScreenHeight();
        DrawRectangle(14, h - 40, 820, 28, {10, 14, 26, 195});
        DrawText("Flight: W/S Thrust | A/D Turn | Up/Down Pitch | Q/E Up/Down | Shift Boost | R Reset",
                 24, h - 33, 15, LIGHTGRAY);

        if (ship.impactTimer > 0.0f) {
            const int w = GetScreenWidth();
            DrawText("HULL IMPACT!", w / 2 - 95, 28, 28, RED);
        }

        EndDrawing();
    }

    UnloadMaterial(normalMat);
    UnloadMaterial(collideMat);
    UnloadShader(instShader);
    UnloadMesh(rockMesh);
    CloseWindow();
    return 0;
}
