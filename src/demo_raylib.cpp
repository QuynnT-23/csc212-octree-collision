#include "brute_force.hpp"
#include "math3d.hpp"
#include "octree.hpp"
#include "simulation.hpp"
#include "uniform_grid.hpp"

#include "raylib.h"
#include "raymath.h"

#include <algorithm>
#include <array>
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

const char* kShipVS = R"(
#version 330
in vec3 vertexPosition;
in vec2 vertexTexCoord;
in vec3 vertexNormal;

uniform mat4 mvp;
uniform mat4 matModel;

out vec2 fragTexCoord;
out vec3 fragNormal;

void main()
{
    fragTexCoord = vertexTexCoord;
    fragNormal = normalize(mat3(matModel) * vertexNormal);
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
)";

const char* kShipFS = R"(
#version 330
in vec2 fragTexCoord;
in vec3 fragNormal;

uniform sampler2D texture0;
uniform vec4 colDiffuse;

out vec4 finalColor;

void main()
{
    vec4 texel = texture(texture0, fragTexCoord) * colDiffuse;
    vec3 n = normalize(fragNormal);
    vec3 sunDir = normalize(vec3(0.55, 0.75, 0.40));
    float diff = max(dot(n, sunDir), 0.0);
    float backRim = max(dot(n, -sunDir), 0.0) * 0.25;
    vec3 lit = texel.rgb * (0.35 + 0.78 * diff + backRim);
    finalColor = vec4(lit, texel.a);
}
)";

struct ShipSkinInfo {
    const char* name;
    const char* path;
    Color badgeColor;
};

constexpr std::array<ShipSkinInfo, 5> kShipSkins = {{
    {"Blue", "assets/ship/Omen_Blue.png", {110, 210, 255, 255}},
    {"Orange", "assets/ship/Omen_Orange.png", {255, 165, 70, 255}},
    {"Green", "assets/ship/Omen_Green.png", {90, 235, 150, 255}},
    {"Purple", "assets/ship/Omen_Purple.png", {195, 125, 255, 255}},
    {"Red", "assets/ship/Omen_Red.png", {255, 95, 95, 255}},
}};

std::string resolveAssetPath(const char* relPath) {
    if (FileExists(relPath)) {
        return relPath;
    }
    const std::string nested = std::string("csc212-octree-collison/") + relPath;
    if (FileExists(nested.c_str())) {
        return nested;
    }
    return relPath;
}

void applyShipSkin(Model& model, const std::array<Texture2D, 5>& textures, std::size_t skinIdx) {
    const Texture2D& tex = textures[skinIdx];
    if (tex.id == 0) {
        return;
    }
    for (int i = 0; i < model.materialCount; ++i) {
        SetMaterialTexture(&model.materials[i], MATERIAL_MAP_DIFFUSE, tex);
        model.materials[i].maps[MATERIAL_MAP_DIFFUSE].color = WHITE;
    }
}

struct PlayerShip {
    Vector3 position{0.0f, 35.0f, -240.0f};
    Vector3 velocity{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;    // radians, 0 points toward +Z
    float pitch = 0.0f;  // radians
    float bank = 0.0f;   // visual wing roll
    float radius = 7.5f;
    float impactTimer = 0.0f;
    float fireCooldown = 0.0f;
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

struct BlasterBolt {
    Vec3 prevPos;
    Vec3 pos;
    Vec3 vel;
    float life = 0.0f;
    float radius = 2.2f;
};

struct SparkParticle {
    Vector3 pos;
    Vector3 vel;
    float life = 0.0f;
    float maxLife = 0.5f;
    Color color{255, 180, 60, 255};
};

Vec3 toVec3(Vector3 v) { return {v.x, v.y, v.z}; }
Vector3 toRayVec(const Vec3& v) { return {v.x, v.y, v.z}; }

bool segmentHitsSphere(const Vec3& a, const Vec3& b, const Vec3& center, float radius) {
    const Vec3 ab = b - a;
    const float abLenSq = ab.lengthSq();
    float t = 0.0f;
    if (abLenSq > 1e-6f) {
        t = std::clamp(Vec3::dot(center - a, ab) / abLenSq, 0.0f, 1.0f);
    }
    const Vec3 closest = a + ab * t;
    return Vec3::distanceSq(closest, center) <= radius * radius;
}

void queryActiveRegion(SolverKind solver,
                       const AABB& region,
                       const Octree& octree,
                       const UniformGrid3D& grid32,
                       const UniformGrid3D& grid64,
                       const std::vector<Body>& bodies,
                       std::vector<uint32_t>& outIndices) {
    if (solver == SolverKind::OctreeMode) {
        octree.queryAABB(region, bodies, outIndices);
    } else if (solver == SolverKind::Grid32Mode) {
        grid32.queryAABB(region, bodies, outIndices);
    } else if (solver == SolverKind::Grid64Mode) {
        grid64.queryAABB(region, bodies, outIndices);
    } else {
        outIndices.clear();
        for (uint32_t i = 0; i < static_cast<uint32_t>(bodies.size()); ++i) {
            if (bodies[i].bounds().intersects(region)) {
                outIndices.push_back(i);
            }
        }
    }
}

void spawnExplosionSparks(std::vector<SparkParticle>& sparks,
                          const Vec3& origin,
                          std::mt19937& rng,
                          int count) {
    std::uniform_real_distribution<float> dirDist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> speedDist(35.0f, 130.0f);
    std::uniform_real_distribution<float> lifeDist(0.25f, 0.65f);
    static const Color kPalette[3] = {
        {255, 220, 90, 255},
        {255, 130, 50, 255},
        {120, 235, 255, 255},
    };

    for (int i = 0; i < count; ++i) {
        Vec3 dir{dirDist(rng), dirDist(rng), dirDist(rng)};
        const float len = dir.length();
        if (len > 1e-4f) {
            dir = dir / len;
        } else {
            dir = {0.0f, 1.0f, 0.0f};
        }
        const float maxLife = lifeDist(rng);
        sparks.push_back({
            toRayVec(origin),
            toRayVec(dir * speedDist(rng)),
            maxLife,
            maxLife,
            kPalette[i % 3],
        });
    }
}

void respawnAsteroid(Body& b,
                     std::size_t idx,
                     const SimulationScene& scene,
                     const SimulationConfig& cfg,
                     DistributionMode mode,
                     std::mt19937& rng) {
    const Vec3 minB = cfg.worldBounds.min;
    const Vec3 maxB = cfg.worldBounds.max;

    if (mode == DistributionMode::Uniform || scene.clusterHubs.empty()) {
        std::uniform_real_distribution<float> dx(minB.x + b.radius, maxB.x - b.radius);
        std::uniform_real_distribution<float> dy(minB.y + b.radius, maxB.y - b.radius);
        std::uniform_real_distribution<float> dz(minB.z + b.radius, maxB.z - b.radius);
        std::uniform_real_distribution<float> dv(-cfg.maxSpeed, cfg.maxSpeed);
        b.position = {dx(rng), dy(rng), dz(rng)};
        b.velocity = {dv(rng), dv(rng), dv(rng)};
        return;
    }

    const Vec3& hub = scene.clusterHubs[idx % scene.clusterHubs.size()];
    std::normal_distribution<float> offsetDist(0.0f, cfg.clusterStdDev * 1.15f);
    Vec3 offset{offsetDist(rng), offsetDist(rng), offsetDist(rng)};
    float len = offset.length();
    if (len < cfg.clusterStdDev) {
        offset = (len > 1e-4f) ? (offset * (cfg.clusterStdDev / len)) : Vec3{cfg.clusterStdDev, 0.0f, 0.0f};
        len = offset.length();
    }

    b.position = {
        std::clamp(hub.x + offset.x, minB.x + b.radius, maxB.x - b.radius),
        std::clamp(hub.y + offset.y, minB.y + b.radius, maxB.y - b.radius),
        std::clamp(hub.z + offset.z, minB.z + b.radius, maxB.z - b.radius),
    };

    const Vec3 axis = (std::abs(offset.y) < 0.9f * len) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    Vec3 tangent{
        offset.y * axis.z - offset.z * axis.y,
        offset.z * axis.x - offset.x * axis.z,
        offset.x * axis.y - offset.y * axis.x,
    };
    const float tLen = tangent.length();
    tangent = (tLen > 1e-4f) ? (tangent / tLen) : Vec3{0.0f, 0.0f, 1.0f};
    b.velocity = tangent * (std::sqrt(cfg.clusterOrbitStiffness) * len);
}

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
    ship.bank = 0.0f;
    ship.impactTimer = 0.0f;
    ship.fireCooldown = 0.0f;
}

void updateShip(PlayerShip& ship, const AABB& worldBounds, float dt) {
    const float turnRate = 1.85f;
    const float pitchRate = 1.45f;

    float turnInput = 0.0f;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) {
        ship.yaw += turnRate * dt;
        turnInput -= 1.0f;
    }
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) {
        ship.yaw -= turnRate * dt;
        turnInput += 1.0f;
    }
    ship.bank += (turnInput * 0.45f - ship.bank) * std::min(1.0f, 8.0f * dt);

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
    if (ship.fireCooldown > 0.0f) {
        ship.fireCooldown = std::max(0.0f, ship.fireCooldown - dt);
    }
}

void drawShipModel(const PlayerShip& ship, Model* omenModel, bool hasOmenModel) {
    const Vector3 fwd = Vector3Normalize(ship.forward());
    const Vector3 baseLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
    const Vector3 baseUp = Vector3CrossProduct(fwd, baseLeft);

    const float cb = std::cos(ship.bank);
    const float sb = std::sin(ship.bank);
    const Vector3 left = Vector3Add(Vector3Scale(baseLeft, cb), Vector3Scale(baseUp, sb));
    const Vector3 up = Vector3CrossProduct(fwd, left);

    if (hasOmenModel && omenModel != nullptr) {
        constexpr float kShipScale = 1.35f;
        Matrix xform = MatrixIdentity();
        xform.m0 = left.x * kShipScale;
        xform.m1 = left.y * kShipScale;
        xform.m2 = left.z * kShipScale;
        xform.m4 = up.x * kShipScale;
        xform.m5 = up.y * kShipScale;
        xform.m6 = up.z * kShipScale;
        xform.m8 = fwd.x * kShipScale;
        xform.m9 = fwd.y * kShipScale;
        xform.m10 = fwd.z * kShipScale;
        omenModel->transform = xform;

        const Color tint = (ship.impactTimer > 0.0f) ? Color{255, 110, 110, 255} : WHITE;
        DrawModel(*omenModel, ship.position, 1.0f, tint);

        if (IsKeyDown(KEY_W)) {
            const Vector3 thruster = Vector3Add(ship.position, Vector3Scale(fwd, -5.2f));
            const Vector3 exhaust = Vector3Add(thruster, Vector3Scale(fwd, -7.0f));
            DrawCylinderEx(thruster, exhaust, 2.2f, 0.2f, 8, ORANGE);
            DrawCylinderEx(thruster, Vector3Add(thruster, Vector3Scale(fwd, -4.0f)), 1.2f, 0.1f, 6, GOLD);
        }
        return;
    }

    const Vector3 right = Vector3Scale(left, -1.0f);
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
    Matrix m = MatrixIdentity();
    m.m0 = b.radius;
    m.m5 = b.radius;
    m.m10 = b.radius;
    m.m12 = b.position.x;
    m.m13 = b.position.y;
    m.m14 = b.position.z;
    return m;
}

float wrapDegrees360(float deg) {
    float r = std::fmod(deg, 360.0f);
    if (r < 0.0f) {
        r += 360.0f;
    }
    return r;
}

float wrapDegrees180(float deg) {
    float r = wrapDegrees360(deg);
    if (r > 180.0f) {
        r -= 360.0f;
    }
    return r;
}

void drawHudFrame(int x, int y, int w, int h, Color accent, unsigned char bgAlpha = 205) {
    DrawRectangle(x, y, w, h, {8, 13, 24, bgAlpha});
    DrawRectangleLines(x, y, w, h, {45, 74, 118, 170});

    const int len = 11;
    const int t = 2;
    // Top-left
    DrawRectangle(x, y, len, t, accent);
    DrawRectangle(x, y, t, len, accent);
    // Top-right
    DrawRectangle(x + w - len, y, len, t, accent);
    DrawRectangle(x + w - t, y, t, len, accent);
    // Bottom-left
    DrawRectangle(x, y + h - t, len, t, accent);
    DrawRectangle(x, y + h - len, t, len, accent);
    // Bottom-right
    DrawRectangle(x + w - len, y + h - t, len, t, accent);
    DrawRectangle(x + w - t, y + h - len, t, len, accent);
}

void drawProgressBar(int x, int y, int w, int h, float frac, Color fill, Color bg) {
    const float clamped = std::clamp(frac, 0.0f, 1.0f);
    DrawRectangle(x, y, w, h, bg);
    const int fillW = static_cast<int>(std::round(static_cast<float>(w) * clamped));
    if (fillW > 0) {
        DrawRectangle(x, y, fillW, h, fill);
    }
    DrawRectangleLines(x, y, w, h, {70, 105, 150, 160});
}

void drawSolverPanel(SolverKind solver,
                     DistributionMode distMode,
                     std::size_t bodyCount,
                     double buildMs,
                     double queryMs,
                     const BroadPhaseStats& stats,
                     std::size_t pairCount,
                     bool chaseCamera,
                     bool showWireframes,
                     bool highlightCollisions,
                     bool paused) {
    const int x = 16;
    const int y = 16;
    const int w = 456;
    const int h = 238;
    const Color sCol = solverColor(solver);

    drawHudFrame(x, y, w, h, sCol);

    // Header bar
    DrawRectangle(x + 2, y + 2, w - 4, 30, {16, 26, 46, 220});
    DrawText(TextFormat("SOLVER [TAB]: %s", solverName(solver)), x + 12, y + 8, 17, sCol);
    if (paused) {
        DrawRectangle(x + w - 76, y + 6, 66, 20, {200, 60, 60, 210});
        DrawText("PAUSED", x + w - 70, y + 9, 13, WHITE);
    }

    // FPS & frame budget bar (against 60 FPS = 16.67 ms)
    const int fps = GetFPS();
    const float frameMs = GetFrameTime() * 1000.0f;
    const Color fpsCol = (fps >= 55) ? GREEN : ((fps >= 30) ? GOLD : RED);
    DrawText(TextFormat("FPS %d", fps), x + 12, y + 40, 20, fpsCol);
    DrawText(TextFormat("Frame %.2f ms", frameMs), x + 108, y + 43, 15, LIGHTGRAY);
    drawProgressBar(x + 235, y + 45, w - 249, 10, static_cast<float>(fps) / 120.0f, fpsCol, {20, 30, 48, 220});

    // Mode & body count
    DrawText(TextFormat("Mode [M]: %s", (distMode == DistributionMode::Clustered ? "Clustered Orbit" : "Uniform Scatter")),
             x + 12, y + 70, 15, RAYWHITE);
    DrawText(TextFormat("Bodies [+/-]: %zu", bodyCount), x + 292, y + 70, 15, Color{150, 220, 255, 255});

    // Broad-phase Build vs Query split bar
    const double totalMs = buildMs + queryMs;
    DrawText(TextFormat("Broad-Phase: Build %.2f ms  |  Query %.2f ms  |  Total %.2f ms",
                        buildMs, queryMs, totalMs),
             x + 12, y + 96, 14, SKYBLUE);

    const int barX = x + 12;
    const int barY = y + 116;
    const int barW = w - 24;
    const int barH = 10;
    DrawRectangle(barX, barY, barW, barH, {18, 28, 45, 220});
    constexpr double kBudgetMs = 16.67;
    const float buildFrac = static_cast<float>(std::min(1.0, buildMs / kBudgetMs));
    const float queryFrac = static_cast<float>(std::min(1.0 - buildFrac, queryMs / kBudgetMs));
    const int buildPx = static_cast<int>(std::round(buildFrac * static_cast<float>(barW)));
    const int queryPx = static_cast<int>(std::round(queryFrac * static_cast<float>(barW)));
    if (buildPx > 0) {
        DrawRectangle(barX, barY, buildPx, barH, {70, 195, 255, 235});
    }
    if (queryPx > 0) {
        DrawRectangle(barX + buildPx, barY, queryPx, barH, sCol);
    }
    DrawRectangleLines(barX, barY, barW, barH, {70, 105, 150, 160});

    // Structural & collision stats
    DrawText(TextFormat("Memory: %.1f KB   |   Units: %zu   |   Active: %zu",
                        static_cast<double>(stats.memoryBytes) / 1024.0,
                        stats.structureUnits,
                        stats.activeUnits),
             x + 12, y + 136, 15, LIGHTGRAY);

    DrawText(TextFormat("Candidate Checks: %zu   |   Colliding Pairs: %zu",
                        stats.candidateChecks, pairCount),
             x + 12, y + 162, 15, ORANGE);

    DrawText(TextFormat("Cam [F]: %s   |   Grid [V]: %s   |   Hits [H]: %s",
                        chaseCamera ? "Chase" : "Orbit",
                        showWireframes ? "ON" : "OFF",
                        highlightCollisions ? "ON" : "OFF"),
             x + 12, y + 188, 15, Color{170, 210, 245, 255});

    DrawText("HUD [C]: Full   |   Pause [P]   |   Reset [R]",
             x + 12, y + 213, 14, {140, 160, 185, 255});
}

void drawCombatPanel(int screenW,
                     int score,
                     int destroyedCount,
                     int combo,
                     float comboTimer,
                     float fireCooldown,
                     std::size_t activeBolts) {
    const int w = 264;
    const int h = 136;
    const int x = screenW - w - 16;
    const int y = 16;

    const Color accent = (combo >= 4) ? Color{255, 195, 65, 255} : Color{90, 225, 255, 255};
    drawHudFrame(x, y, w, h, accent);

    DrawRectangle(x + 2, y + 2, w - 4, 26, {16, 26, 46, 220});
    DrawText("TACTICAL COMBAT", x + 12, y + 7, 15, {160, 210, 255, 255});

    DrawText(TextFormat("SCORE  %d", score), x + 12, y + 36, 22, GOLD);
    DrawText(TextFormat("Blasted: %d", destroyedCount), x + 12, y + 66, 16, RAYWHITE);

    const Color comboCol = (combo >= 8) ? Color{255, 110, 220, 255}
                         : ((combo >= 4) ? GOLD : Color{110, 240, 255, 255});
    const char* comboStr = TextFormat("x%d", combo);
    const int comboW = MeasureText(comboStr, 22);
    DrawText(comboStr, x + w - 12 - comboW, y + 62, 22, comboCol);

    // Combo decay timer bar (max 2.5s)
    drawProgressBar(x + 12, y + 90, w - 24, 7, comboTimer / 2.5f, comboCol, {20, 30, 48, 220});

    // Blaster cadence readiness bar (max cooldown 0.11s)
    const float readyFrac = 1.0f - std::clamp(fireCooldown / 0.11f, 0.0f, 1.0f);
    DrawText(TextFormat("BLASTER %s  |  Bolts: %zu",
                        (fireCooldown <= 0.005f) ? "RDY" : "CYC",
                        activeBolts),
             x + 12, y + 106, 14, LIGHTGRAY);
    drawProgressBar(x + 188, y + 109, w - 200, 8, readyFrac, {90, 245, 255, 255}, {20, 30, 48, 220});
}

void drawCompassTape(const PlayerShip& ship,
                     const SimulationScene& scene,
                     DistributionMode distMode,
                     int screenW,
                     bool chaseCamera,
                     bool paused) {
    const int w = (screenW >= 1360) ? 360 : std::max(220, screenW - 800);
    const int h = 44;
    const int x = screenW / 2 - w / 2;
    const int y = 16;

    drawHudFrame(x, y, w, h, {90, 200, 255, 220}, 190);

    const float headingDeg = wrapDegrees360(-ship.yaw * RAD2DEG);
    const int centerX = x + w / 2;
    constexpr float kPxPerDeg = 3.2f;
    constexpr float kHalfFovDeg = 52.0f;

    BeginScissorMode(x + 6, y + 2, w - 12, h - 4);

    // Tick marks every 15 degrees
    for (int deg = 0; deg < 360; deg += 15) {
        const float delta = wrapDegrees180(static_cast<float>(deg) - headingDeg);
        if (std::abs(delta) > kHalfFovDeg) {
            continue;
        }
        const int tx = centerX + static_cast<int>(std::round(delta * kPxPerDeg));
        const bool major = (deg % 45 == 0);
        const int tickTop = major ? (y + 20) : (y + 26);
        DrawLine(tx, tickTop, tx, y + 34, major ? Color{180, 225, 255, 220} : Color{100, 140, 180, 170});

        if (major) {
            const char* label = nullptr;
            switch (deg) {
                case 0: label = "N"; break;
                case 45: label = "NE"; break;
                case 90: label = "E"; break;
                case 135: label = "SE"; break;
                case 180: label = "S"; break;
                case 225: label = "SW"; break;
                case 270: label = "W"; break;
                case 315: label = "NW"; break;
                default: break;
            }
            if (label != nullptr) {
                const int tw = MeasureText(label, 12);
                DrawText(label, tx - tw / 2, y + 6, 12, (deg == 0) ? GOLD : Color{185, 225, 255, 230});
            }
        }
    }

    // Cluster hub markers along the compass tape
    if (distMode == DistributionMode::Clustered) {
        for (const Vec3& hub : scene.clusterHubs) {
            const float dx = hub.x - ship.position.x;
            const float dz = hub.z - ship.position.z;
            if (dx * dx + dz * dz < 1.0f) {
                continue;
            }
            const float targetHeading = wrapDegrees360(-std::atan2(dx, dz) * RAD2DEG);
            const float delta = wrapDegrees180(targetHeading - headingDeg);
            if (std::abs(delta) <= kHalfFovDeg) {
                const int mx = centerX + static_cast<int>(std::round(delta * kPxPerDeg));
                DrawPoly({static_cast<float>(mx), static_cast<float>(y + 37)}, 4, 4.5f, 0.0f, GOLD);
            }
        }
    }

    EndScissorMode();

    // Center lubber needle & digital heading pill
    DrawTriangle(
        {static_cast<float>(centerX), static_cast<float>(y + 34)},
        {static_cast<float>(centerX - 5), static_cast<float>(y + 42)},
        {static_cast<float>(centerX + 5), static_cast<float>(y + 42)},
        {90, 245, 255, 255});

    const int hdgInt = static_cast<int>(std::round(headingDeg)) % 360;
    const char* hdgText = TextFormat("HDG %03d", hdgInt);
    const int hdgW = MeasureText(hdgText, 13);
    DrawRectangle(centerX - 34, y + h + 4, 68, 18, {10, 16, 30, 215});
    DrawRectangleLines(centerX - 34, y + h + 4, 68, 18, {75, 115, 170, 190});
    DrawText(hdgText, centerX - hdgW / 2, y + h + 7, 13, {175, 235, 255, 255});

    if (!chaseCamera) {
        const char* orbitMsg = "SECTOR ORBIT VIEW [F]";
        const int mw = MeasureText(orbitMsg, 14);
        DrawRectangle(centerX - mw / 2 - 10, y + h + 28, mw + 20, 22, {20, 35, 65, 210});
        DrawRectangleLines(centerX - mw / 2 - 10, y + h + 28, mw + 20, 22, SKYBLUE);
        DrawText(orbitMsg, centerX - mw / 2, y + h + 32, 14, SKYBLUE);
    } else if (paused) {
        const char* pauseMsg = "SIMULATION PAUSED [P]";
        const int mw = MeasureText(pauseMsg, 14);
        DrawRectangle(centerX - mw / 2 - 10, y + h + 28, mw + 20, 22, {65, 22, 22, 220});
        DrawRectangleLines(centerX - mw / 2 - 10, y + h + 28, mw + 20, 22, RED);
        DrawText(pauseMsg, centerX - mw / 2, y + h + 32, 14, WHITE);
    }
}

void drawAttitudeAndReticle(const PlayerShip& ship,
                            const Camera3D& camera,
                            const std::vector<Body>& bodies,
                            const std::vector<uint8_t>& collidingFlags,
                            int lockedIdx,
                            float hitMarkerTimer) {
    const Vector3 fwd = ship.forward();
    const Vector3 aimWorld = Vector3Add(ship.position, Vector3Scale(fwd, 180.0f));
    const Vector2 reticle = GetWorldToScreen(aimWorld, camera);
    const float rx = reticle.x;
    const float ry = reticle.y;

    // Artificial horizon wings & pitch ladder rotated by -ship.bank
    const float roll = -ship.bank;
    const float cr = std::cos(roll);
    const float sr = std::sin(roll);
    auto rotPt = [rx, ry, cr, sr](float lx, float ly) -> Vector2 {
        return {rx + lx * cr - ly * sr, ry + lx * sr + ly * cr};
    };

    const float pitchOffsetPx = ship.pitch * 90.0f;
    const Color horizonCol{100, 195, 245, 95};
    DrawLineEx(rotPt(-88.0f, pitchOffsetPx), rotPt(-46.0f, pitchOffsetPx), 1.5f, horizonCol);
    DrawLineEx(rotPt(46.0f, pitchOffsetPx), rotPt(88.0f, pitchOffsetPx), 1.5f, horizonCol);
    DrawLineEx(rotPt(-46.0f, pitchOffsetPx), rotPt(-46.0f, pitchOffsetPx + 6.0f), 1.5f, horizonCol);
    DrawLineEx(rotPt(46.0f, pitchOffsetPx), rotPt(46.0f, pitchOffsetPx + 6.0f), 1.5f, horizonCol);

    for (int sign : {-1, 1}) {
        const float py = pitchOffsetPx + static_cast<float>(sign) * 42.0f;
        DrawLineEx(rotPt(-28.0f, py), rotPt(-14.0f, py), 1.0f, {100, 195, 245, 70});
        DrawLineEx(rotPt(14.0f, py), rotPt(28.0f, py), 1.0f, {100, 195, 245, 70});
    }

    // Flight-path / velocity vector marker (shows drift relative to aim)
    const float speed = Vector3Length(ship.velocity);
    if (speed > 12.0f) {
        const Vector3 velDir = Vector3Scale(ship.velocity, 1.0f / speed);
        const Vector3 camFwd = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
        if (Vector3DotProduct(velDir, camFwd) > 0.1f) {
            const Vector2 fpm = GetWorldToScreen(Vector3Add(ship.position, Vector3Scale(velDir, 180.0f)), camera);
            const Color fpmCol{90, 235, 255, 165};
            DrawCircleLines(static_cast<int>(fpm.x), static_cast<int>(fpm.y), 6.0f, fpmCol);
            DrawLine(static_cast<int>(fpm.x) - 11, static_cast<int>(fpm.y),
                     static_cast<int>(fpm.x) - 6, static_cast<int>(fpm.y), fpmCol);
            DrawLine(static_cast<int>(fpm.x) + 6, static_cast<int>(fpm.y),
                     static_cast<int>(fpm.x) + 11, static_cast<int>(fpm.y), fpmCol);
            DrawLine(static_cast<int>(fpm.x), static_cast<int>(fpm.y) - 11,
                     static_cast<int>(fpm.x), static_cast<int>(fpm.y) - 6, fpmCol);
        }
    }

    // Center aiming reticle
    const Color retCol = (lockedIdx >= 0) ? Color{90, 255, 170, 230} : Color{180, 225, 255, 180};
    DrawCircleLines(static_cast<int>(rx), static_cast<int>(ry), 15.0f, retCol);
    DrawLine(static_cast<int>(rx) - 22, static_cast<int>(ry), static_cast<int>(rx) - 9, static_cast<int>(ry), retCol);
    DrawLine(static_cast<int>(rx) + 9, static_cast<int>(ry), static_cast<int>(rx) + 22, static_cast<int>(ry), retCol);
    DrawLine(static_cast<int>(rx), static_cast<int>(ry) - 22, static_cast<int>(rx), static_cast<int>(ry) - 9, retCol);
    DrawLine(static_cast<int>(rx), static_cast<int>(ry) + 9, static_cast<int>(rx), static_cast<int>(ry) + 22, retCol);

    if (hitMarkerTimer > 0.0f) {
        DrawLine(static_cast<int>(rx) - 11, static_cast<int>(ry) - 11,
                 static_cast<int>(rx) + 11, static_cast<int>(ry) + 11, GOLD);
        DrawLine(static_cast<int>(rx) - 11, static_cast<int>(ry) + 11,
                 static_cast<int>(rx) + 11, static_cast<int>(ry) - 11, GOLD);
    }

    // Projected target-lock diamond & telemetry tag
    if (lockedIdx >= 0 && static_cast<std::size_t>(lockedIdx) < bodies.size()) {
        const Body& target = bodies[static_cast<std::size_t>(lockedIdx)];
        const Vector3 tWorld = toRayVec(target.position);
        const Vector3 camFwd = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
        if (Vector3DotProduct(Vector3Subtract(tWorld, camera.position), camFwd) > 0.0f) {
            const Vector2 tScreen = GetWorldToScreen(tWorld, camera);
            const int tx = static_cast<int>(tScreen.x);
            const int ty = static_cast<int>(tScreen.y);
            const int b = 18;
            const int arm = 7;
            const Color lockCol{90, 255, 170, 235};

            DrawLine(tx - b, ty - b, tx - b + arm, ty - b, lockCol);
            DrawLine(tx - b, ty - b, tx - b, ty - b + arm, lockCol);
            DrawLine(tx + b, ty - b, tx + b - arm, ty - b, lockCol);
            DrawLine(tx + b, ty - b, tx + b, ty - b + arm, lockCol);
            DrawLine(tx - b, ty + b, tx - b + arm, ty + b, lockCol);
            DrawLine(tx - b, ty + b, tx - b, ty + b - arm, lockCol);
            DrawLine(tx + b, ty + b, tx + b - arm, ty + b, lockCol);
            DrawLine(tx + b, ty + b, tx + b, ty + b - arm, lockCol);

            const float dist = Vector3Distance(ship.position, tWorld);
            const bool isColliding = static_cast<std::size_t>(lockedIdx) < collidingFlags.size() &&
                                     collidingFlags[static_cast<std::size_t>(lockedIdx)] != 0;
            DrawText(TextFormat("LOCK %.0fu  R%.1f%s", dist, target.radius, isColliding ? " [COL]" : ""),
                     tx + b + 6, ty - 7, 13, isColliding ? ORANGE : lockCol);
        }
    }
}

void drawShipTelemetryPanel(const PlayerShip& ship,
                            const AABB& worldBounds,
                            float nearestHazardDist,
                            bool boosting,
                            std::size_t skinIdx,
                            int screenH) {
    const int w = 296;
    const int h = 136;
    const int x = 16;
    const int y = screenH - h - 16;

    const bool proximityAlert = nearestHazardDist < 28.0f;
    const Color accent = (ship.impactTimer > 0.0f) ? RED : (proximityAlert ? ORANGE : SKYBLUE);
    drawHudFrame(x, y, w, h, accent);

    DrawRectangle(x + 2, y + 2, w - 4, 24, {16, 26, 46, 220});
    DrawText("SHIP TELEMETRY", x + 12, y + 6, 14, {160, 210, 255, 255});
    if (boosting) {
        DrawRectangle(x + w - 68, y + 5, 58, 18, {255, 145, 40, 215});
        DrawText("BOOST", x + w - 61, y + 8, 12, {10, 14, 26, 255});
    } else {
        const ShipSkinInfo& skin = kShipSkins[skinIdx];
        DrawRectangle(x + w - 18, y + 8, 10, 10, skin.badgeColor);
        const char* skinLbl = TextFormat("[K] %s", skin.name);
        const int sw = MeasureText(skinLbl, 12);
        DrawText(skinLbl, x + w - 24 - sw, y + 7, 12, skin.badgeColor);
    }

    // Speed readout + thrust gauge
    const float speed = Vector3Length(ship.velocity);
    const Color spdCol = boosting ? ORANGE : Color{110, 235, 255, 255};
    DrawText(TextFormat("SPD  %3.0f u/s", speed), x + 12, y + 34, 18, spdCol);
    drawProgressBar(x + 148, y + 38, w - 160, 10, speed / 210.0f, spdCol, {20, 30, 48, 220});

    // Hull hits & proximity status
    const Color hullCol = (ship.impactTimer > 0.0f) ? RED : (proximityAlert ? GOLD : GREEN);
    DrawText(TextFormat("Hull Hits: %d", ship.hullHits), x + 12, y + 62, 16,
             (ship.impactTimer > 0.0f) ? RED : RAYWHITE);
    if (nearestHazardDist < 999.0f) {
        DrawText(TextFormat("Nearest: %.1fu", nearestHazardDist), x + 150, y + 63, 15, hullCol);
    } else {
        DrawText("Nearest: CLEAR", x + 150, y + 63, 15, Color{130, 200, 165, 255});
    }

    // Position & attitude
    const int pitchDeg = static_cast<int>(std::round(ship.pitch * RAD2DEG));
    DrawText(TextFormat("POS  %+.0f, %+.0f, %+.0f", ship.position.x, ship.position.y, ship.position.z),
             x + 12, y + 88, 14, LIGHTGRAY);

    const float edgeMargin = 85.0f;
    const bool nearWall =
        ship.position.x < worldBounds.min.x + edgeMargin || ship.position.x > worldBounds.max.x - edgeMargin ||
        ship.position.y < worldBounds.min.y + edgeMargin || ship.position.y > worldBounds.max.y - edgeMargin ||
        ship.position.z < worldBounds.min.z + edgeMargin || ship.position.z > worldBounds.max.z - edgeMargin;

    if (nearWall) {
        DrawText("SECTOR BOUNDARY", x + 12, y + 110, 14, ORANGE);
    } else {
        DrawText(TextFormat("Pitch: %+d deg   |   Radar Range: 90u", pitchDeg),
                 x + 12, y + 110, 14, {140, 170, 205, 255});
    }
}

void drawProximityRadar(const PlayerShip& ship,
                        const SimulationScene& scene,
                        DistributionMode distMode,
                        const std::vector<uint32_t>& shipNearby,
                        const std::vector<uint8_t>& collidingFlags,
                        int lockedIdx,
                        int screenW,
                        int screenH) {
    const int boxW = 204;
    const int boxH = 212;
    const int x = screenW - boxW - 16;
    const int y = screenH - boxH - 16;
    const int cx = x + boxW / 2;
    const int cy = y + 106;
    const float scopeRadius = 76.0f;
    constexpr float kRadarRange = 90.0f;

    drawHudFrame(x, y, boxW, boxH, {90, 225, 255, 220});
    DrawText("SPATIAL RADAR", x + 12, y + 7, 14, {160, 210, 255, 255});
    const char* contactStr = TextFormat("%zu", shipNearby.size());
    const int contactW = MeasureText(contactStr, 14);
    DrawText(contactStr, x + boxW - 12 - contactW, y + 7, 14, {110, 240, 255, 255});

    // Radar scope rings & crosshairs
    DrawCircle(cx, cy, scopeRadius, {10, 20, 36, 225});
    DrawCircleLines(cx, cy, scopeRadius, {70, 130, 190, 180});
    DrawCircleLines(cx, cy, scopeRadius * 0.66f, {50, 95, 140, 130});
    DrawCircleLines(cx, cy, scopeRadius * 0.33f, {50, 95, 140, 130});
    DrawLine(cx - static_cast<int>(scopeRadius), cy, cx + static_cast<int>(scopeRadius), cy, {45, 85, 125, 110});
    DrawLine(cx, cy - static_cast<int>(scopeRadius), cx, cy + static_cast<int>(scopeRadius), {45, 85, 125, 110});

    // Forward field-of-view cone lines
    DrawLine(cx, cy, cx - 34, cy - 68, {85, 185, 235, 90});
    DrawLine(cx, cy, cx + 34, cy - 68, {85, 185, 235, 90});

    // World XZ forward & screen-right basis for ship-relative orientation
    const float sy = std::sin(ship.yaw);
    const float cyaw = std::cos(ship.yaw);
    const float fwdX = sy;
    const float fwdZ = cyaw;
    const float rightX = -cyaw;
    const float rightZ = sy;

    // Plot cluster hub bearings on radar rim
    if (distMode == DistributionMode::Clustered) {
        for (const Vec3& hub : scene.clusterHubs) {
            const float dx = hub.x - ship.position.x;
            const float dz = hub.z - ship.position.z;
            const float localRight = dx * rightX + dz * rightZ;
            const float localFwd = dx * fwdX + dz * fwdZ;
            const float len = std::sqrt(localRight * localRight + localFwd * localFwd);
            if (len > 1e-3f) {
                const float rPlot = std::min(scopeRadius - 3.0f, (len / kRadarRange) * scopeRadius);
                const float bx = static_cast<float>(cx) + (localRight / len) * rPlot;
                const float by = static_cast<float>(cy) - (localFwd / len) * rPlot;
                DrawPoly({bx, by}, 4, 3.5f, 0.0f, GOLD);
            }
        }
    }

    // Plot nearby asteroids queried from active spatial index (stepped if crowded to keep HUD fast)
    constexpr std::size_t kMaxBlips = 240;
    const std::size_t step = std::max<std::size_t>(1, shipNearby.size() / kMaxBlips);
    const float scale = scopeRadius / kRadarRange;

    for (std::size_t i = 0; i < shipNearby.size(); i += step) {
        const uint32_t idx = shipNearby[i];
        const Body& b = scene.bodies[idx];
        const float dx = b.position.x - ship.position.x;
        const float dy = b.position.y - ship.position.y;
        const float dz = b.position.z - ship.position.z;

        const float localRight = dx * rightX + dz * rightZ;
        const float localFwd = dx * fwdX + dz * fwdZ;
        float px = localRight * scale;
        float py = -localFwd * scale;

        const float rSq = px * px + py * py;
        const float maxR = scopeRadius - 2.0f;
        if (rSq > maxR * maxR) {
            const float inv = maxR / std::sqrt(rSq);
            px *= inv;
            py *= inv;
        }

        const int bx = cx + static_cast<int>(std::round(px));
        const int by = cy + static_cast<int>(std::round(py));

        const bool isLocked = (static_cast<int>(idx) == lockedIdx);
        const bool isColliding = idx < collidingFlags.size() && collidingFlags[idx] != 0;
        const float distSq3D = dx * dx + dy * dy + dz * dz;

        Color blipCol = {120, 210, 255, 210};
        if (isLocked) {
            blipCol = {90, 255, 170, 255};
        } else if (distSq3D < 28.0f * 28.0f || isColliding) {
            blipCol = {255, 95, 70, 240};
        }

        DrawRectangle(bx - 1, by - 1, isLocked ? 4 : 3, isLocked ? 4 : 3, blipCol);
    }

    // Center ship triangle
    DrawTriangle(
        {static_cast<float>(cx), static_cast<float>(cy - 5)},
        {static_cast<float>(cx - 4), static_cast<float>(cy + 4)},
        {static_cast<float>(cx + 4), static_cast<float>(cy + 4)},
        WHITE);

    DrawText("90u SCOPE  |  FWD UP", x + 22, y + boxH - 20, 12, {135, 165, 200, 255});
}

void drawControlsBar(int screenW, int screenH) {
    const char* text = "W/S Thrust | A/D Turn | Q/E Elev | Shift Boost | Space/Click Fire | K/1-5 Skin | C HUD | R Reset";
    const int textW = MeasureText(text, 14);
    const int padX = 16;
    const int barW = textW + padX * 2;
    const int barH = 28;
    const int x = screenW / 2 - barW / 2;
    const int y = screenH - barH - 16;

    // Only draw centered bar if it won't collide with the bottom-left and bottom-right panels
    if (x > 322 && (x + barW) < (screenW - 230)) {
        drawHudFrame(x, y, barW, barH, {75, 125, 185, 200}, 190);
        DrawText(text, x + padX, y + 7, 14, LIGHTGRAY);
    } else if (screenW > 640) {
        const char* compact = "WASD Fly | Space Fire | K Skin | TAB Solver | C HUD";
        const int cw = MeasureText(compact, 13);
        const int cx = screenW / 2 - (cw + 20) / 2;
        if (cx > 320 && (cx + cw + 20) < (screenW - 228)) {
            drawHudFrame(cx, y, cw + 20, barH, {75, 125, 185, 200}, 190);
            DrawText(compact, cx + 10, y + 7, 13, LIGHTGRAY);
        }
    }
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
    bool compactHud = false;
    float orbitAngle = 0.0f;

    std::mt19937 fxRng(777);
    std::vector<BlasterBolt> bolts;
    std::vector<SparkParticle> sparks;
    std::vector<uint32_t> boltCandidates;
    int score = 0;
    int destroyedCount = 0;
    int combo = 1;
    float comboTimer = 0.0f;
    float hitMarkerTimer = 0.0f;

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

    // Load Omen starfighter model & 5 selectable skins
    Shader shipShader = LoadShaderFromMemory(kShipVS, kShipFS);
    shipShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(shipShader, "mvp");
    shipShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(shipShader, "matModel");

    Model omenModel{};
    bool hasOmenModel = false;
    std::array<Texture2D, 5> shipSkinTextures{};
    std::size_t activeSkin = 0;

    const std::string omenPath = resolveAssetPath("assets/ship/Omen.obj");
    if (FileExists(omenPath.c_str())) {
        omenModel = LoadModel(omenPath.c_str());
        if (omenModel.meshCount > 0) {
            hasOmenModel = true;
            for (int i = 0; i < omenModel.materialCount; ++i) {
                omenModel.materials[i].shader = shipShader;
            }
            for (std::size_t s = 0; s < kShipSkins.size(); ++s) {
                const std::string texPath = resolveAssetPath(kShipSkins[s].path);
                if (FileExists(texPath.c_str())) {
                    shipSkinTextures[s] = LoadTexture(texPath.c_str());
                    SetTextureFilter(shipSkinTextures[s], TEXTURE_FILTER_BILINEAR);
                }
            }
            applyShipSkin(omenModel, shipSkinTextures, activeSkin);
        }
    }

    std::vector<Matrix> normalTransforms;
    std::vector<Matrix> collideTransforms;
    std::vector<uint8_t> collidingFlags;
    std::vector<CollisionPair> pairs;
    std::vector<uint32_t> shipNearby;
    std::vector<uint32_t> aimCandidates;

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
            bolts.clear();
            sparks.clear();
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
        if (IsKeyPressed(KEY_C)) {
            compactHud = !compactHud;
        }
        if (IsKeyPressed(KEY_K)) {
            activeSkin = (activeSkin + 1) % kShipSkins.size();
            if (hasOmenModel) {
                applyShipSkin(omenModel, shipSkinTextures, activeSkin);
            }
        }
        for (std::size_t s = 0; s < kShipSkins.size(); ++s) {
            if (IsKeyPressed(KEY_ONE + static_cast<int>(s))) {
                activeSkin = s;
                if (hasOmenModel) {
                    applyShipSkin(omenModel, shipSkinTextures, activeSkin);
                }
            }
        }
        if (IsKeyPressed(KEY_R)) {
            scene = generateScene(simCfg, distMode);
            bolts.clear();
            sparks.clear();
            resetShip(ship, scene);
            ship.hullHits = 0;
            score = 0;
            destroyedCount = 0;
            combo = 1;
            comboTimer = 0.0f;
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

        if (comboTimer > 0.0f) {
            comboTimer -= dt;
            if (comboTimer <= 0.0f) {
                combo = 1;
            }
        }
        if (hitMarkerTimer > 0.0f) {
            hitMarkerTimer = std::max(0.0f, hitMarkerTimer - dt);
        }

        // Fire twin wing-tip plasma bolts (Space or Left Mouse Button)
        if ((IsKeyDown(KEY_SPACE) || IsMouseButtonDown(MOUSE_BUTTON_LEFT)) &&
            ship.fireCooldown <= 0.0f && chaseCamera) {
            const Vector3 fwd = ship.forward();
            const Vector3 right = Vector3Normalize(ship.right());
            const Vector3 aimPoint = Vector3Add(ship.position, Vector3Scale(fwd, 240.0f));
            const Vector3 shipTail = Vector3Add(ship.position, Vector3Scale(fwd, -3.0f));

            for (int side : {-1, 1}) {
                const Vector3 muzzle = Vector3Add(shipTail, Vector3Scale(right, static_cast<float>(side) * 7.5f));
                const Vector3 dir = Vector3Normalize(Vector3Subtract(aimPoint, muzzle));
                const Vector3 boltVel = Vector3Add(Vector3Scale(dir, 560.0f), ship.velocity);
                bolts.push_back({toVec3(muzzle), toVec3(muzzle), toVec3(boltVel), 1.8f, 2.2f});
            }
            ship.fireCooldown = 0.11f;
        }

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

        // Advance blaster bolts and resolve swept hits via active spatial query
        for (std::size_t i = 0; i < bolts.size();) {
            BlasterBolt& bolt = bolts[i];
            bolt.prevPos = bolt.pos;
            bolt.pos += bolt.vel * dt;
            bolt.life -= dt;

            if (bolt.life <= 0.0f || !simCfg.worldBounds.containsPoint(bolt.pos)) {
                bolts[i] = bolts.back();
                bolts.pop_back();
                continue;
            }

            const Vec3 pad{bolt.radius + 3.5f, bolt.radius + 3.5f, bolt.radius + 3.5f};
            const AABB sweptBox{
                Vec3{std::min(bolt.prevPos.x, bolt.pos.x),
                     std::min(bolt.prevPos.y, bolt.pos.y),
                     std::min(bolt.prevPos.z, bolt.pos.z)} -
                    pad,
                Vec3{std::max(bolt.prevPos.x, bolt.pos.x),
                     std::max(bolt.prevPos.y, bolt.pos.y),
                     std::max(bolt.prevPos.z, bolt.pos.z)} +
                    pad,
            };

            queryActiveRegion(solver, sweptBox, octree, grid32, grid64, scene.bodies, boltCandidates);

            int hitIdx = -1;
            float bestDistSq = 1e30f;
            for (uint32_t idx : boltCandidates) {
                const Body& target = scene.bodies[idx];
                if (segmentHitsSphere(bolt.prevPos, bolt.pos, target.position, target.radius + bolt.radius)) {
                    const float dSq = Vec3::distanceSq(bolt.prevPos, target.position);
                    if (dSq < bestDistSq) {
                        bestDistSq = dSq;
                        hitIdx = static_cast<int>(idx);
                    }
                }
            }

            if (hitIdx >= 0) {
                Body& hitBody = scene.bodies[static_cast<std::size_t>(hitIdx)];
                spawnExplosionSparks(sparks, hitBody.position, fxRng, 14);
                respawnAsteroid(hitBody, static_cast<std::size_t>(hitIdx), scene, simCfg, distMode, fxRng);
                score += 100 * combo;
                combo = std::min(16, combo + 1);
                comboTimer = 2.5f;
                hitMarkerTimer = 0.16f;
                ++destroyedCount;

                bolts[i] = bolts.back();
                bolts.pop_back();
                continue;
            }

            ++i;
        }

        // Update explosion sparks
        for (std::size_t i = 0; i < sparks.size();) {
            sparks[i].pos = Vector3Add(sparks[i].pos, Vector3Scale(sparks[i].vel, dt));
            sparks[i].life -= dt;
            if (sparks[i].life <= 0.0f) {
                sparks[i] = sparks.back();
                sparks.pop_back();
            } else {
                ++i;
            }
        }

        // Ship proximity & hull collision check
        const Vec3 shipPos = toVec3(ship.position);
        const Vec3 radarExt{90.0f, 90.0f, 90.0f};
        const AABB radarBox{shipPos - radarExt, shipPos + radarExt};
        queryActiveRegion(solver, radarBox, octree, grid32, grid64, scene.bodies, shipNearby);

        bool hitThisFrame = false;
        float nearestHazardDist = 999.0f;
        for (uint32_t idx : shipNearby) {
            const Body& b = scene.bodies[idx];
            const float rSum = ship.radius + b.radius;
            const Vec3 diff = shipPos - b.position;
            const float dSq = diff.lengthSq();
            const float surfaceDist = std::max(0.0f, std::sqrt(dSq) - rSum);
            if (surfaceDist < nearestHazardDist) {
                nearestHazardDist = surfaceDist;
            }
            if (dSq <= rSum * rSum && dSq > 1e-6f && !hitThisFrame) {
                const float d = std::sqrt(dSq);
                const Vec3 n = diff / d;
                ship.position = {
                    b.position.x + n.x * (rSum + 1.0f),
                    b.position.y + n.y * (rSum + 1.0f),
                    b.position.z + n.z * (rSum + 1.0f),
                };
                ship.velocity = {n.x * 65.0f, n.y * 65.0f, n.z * 65.0f};
                hitThisFrame = true;
            }
        }
        if (hitThisFrame && ship.impactTimer <= 0.0f) {
            ++ship.hullHits;
            ship.impactTimer = 0.35f;
            spawnExplosionSparks(sparks, shipPos, fxRng, 10);
        }

        // Forward target lock query (180 units ahead of ship)
        int lockedIdx = -1;
        if (chaseCamera) {
            const Vec3 fwd = toVec3(ship.forward());
            const Vec3 aimCenter = shipPos + fwd * 120.0f;
            const Vec3 aimExt{75.0f, 75.0f, 75.0f};
            queryActiveRegion(solver, {aimCenter - aimExt, aimCenter + aimExt},
                              octree, grid32, grid64, scene.bodies, aimCandidates);
            float bestScore = 1e30f;
            for (uint32_t idx : aimCandidates) {
                const Vec3 toTarget = scene.bodies[idx].position - shipPos;
                const float along = Vec3::dot(toTarget, fwd);
                if (along < 15.0f || along > 260.0f) {
                    continue;
                }
                const float perpSq = toTarget.lengthSq() - along * along;
                if (perpSq < 18.0f * 18.0f && along < bestScore) {
                    bestScore = along;
                    lockedIdx = static_cast<int>(idx);
                }
            }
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
        const float targetFov = (chaseCamera && shiftHeld && IsKeyDown(KEY_W)) ? 63.0f : 55.0f;
        camera.fovy += (targetFov - camera.fovy) * std::min(1.0f, 6.0f * dt);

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

        // Draw plasma bolts
        for (const BlasterBolt& bolt : bolts) {
            const Vector3 tail = toRayVec(bolt.prevPos);
            const Vector3 head = toRayVec(bolt.pos);
            DrawCylinderEx(tail, head, 0.9f, 0.9f, 6, {90, 245, 255, 255});
            DrawSphere(head, 1.35f, WHITE);
        }

        // Draw explosion sparks
        for (const SparkParticle& sp : sparks) {
            const float alpha = std::clamp(sp.life / sp.maxLife, 0.0f, 1.0f);
            Color c = sp.color;
            c.a = static_cast<unsigned char>(alpha * 255.0f);
            DrawCube(sp.pos, 1.6f * alpha, 1.6f * alpha, 1.6f * alpha, c);
        }

        drawShipModel(ship, &omenModel, hasOmenModel);

        if (lockedIdx >= 0) {
            drawWireBox(scene.bodies[static_cast<std::size_t>(lockedIdx)].bounds(), {90, 255, 170, 230});
        }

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

        const int w = GetScreenWidth();
        const int h = GetScreenHeight();
        const bool boosting = chaseCamera && shiftHeld && IsKeyDown(KEY_W);

        // Tactical 2D Cockpit HUD
        if (chaseCamera) {
            drawAttitudeAndReticle(ship, camera, scene.bodies, collidingFlags, lockedIdx, hitMarkerTimer);
        }

        drawCompassTape(ship, scene, distMode, w, chaseCamera, paused);
        drawCombatPanel(w, score, destroyedCount, combo, comboTimer, ship.fireCooldown, bolts.size());
        drawProximityRadar(ship, scene, distMode, shipNearby, collidingFlags, lockedIdx, w, h);

        if (!compactHud) {
            drawSolverPanel(solver, distMode, simCfg.bodyCount, buildMs, queryMs, stats, pairs.size(),
                            chaseCamera, showWireframes, highlightCollisions, paused);
            drawShipTelemetryPanel(ship, simCfg.worldBounds, nearestHazardDist, boosting, activeSkin, h);
            drawControlsBar(w, h);
        } else {
            drawHudFrame(16, 16, 210, 32, solverColor(solver), 185);
            DrawText(TextFormat("FPS %d  |  [C] Full HUD", GetFPS()), 26, 24, 15, LIGHTGRAY);
        }

        if (ship.impactTimer > 0.0f) {
            const float alphaFrac = std::clamp(ship.impactTimer / 0.35f, 0.0f, 1.0f);
            const unsigned char edgeAlpha = static_cast<unsigned char>(175.0f * alphaFrac);
            DrawRectangleLinesEx({0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h)},
                                 6.0f, {255, 55, 55, edgeAlpha});

            const char* impactMsg = "! HULL IMPACT !";
            const int iw = MeasureText(impactMsg, 22);
            const int iy = chaseCamera ? 92 : 114;
            DrawRectangle(w / 2 - iw / 2 - 16, iy - 6, iw + 32, 34, {90, 14, 18, 220});
            DrawRectangleLines(w / 2 - iw / 2 - 16, iy - 6, iw + 32, 34, RED);
            DrawText(impactMsg, w / 2 - iw / 2, iy, 22, RED);
        }

        EndDrawing();
    }

    if (hasOmenModel) {
        UnloadModel(omenModel);
    }
    for (Texture2D& tex : shipSkinTextures) {
        if (tex.id != 0) {
            UnloadTexture(tex);
        }
    }
    UnloadShader(shipShader);
    UnloadMaterial(normalMat);
    UnloadMaterial(collideMat);
    UnloadShader(instShader);
    UnloadMesh(rockMesh);
    CloseWindow();
    return 0;
}
