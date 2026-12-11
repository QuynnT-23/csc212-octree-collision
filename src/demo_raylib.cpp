#include "brute_force.hpp"
#include "math3d.hpp"
#include "octree.hpp"
#include "simulation.hpp"
#include "uniform_grid.hpp"

#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"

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

// Anti-aliased HUD text: one TTF atlas rasterised at high resolution and sampled
// with bilinear filtering, so labels stay crisp on Retina screens instead of using
// raylib's tiny built-in pixel font.
Font gHudFont{};
bool gHasHudFont = false;
constexpr float kHudFontScale = 0.9f;
constexpr float kHudFontSpacing = 0.0f;

void hudText(const char* text, int x, int y, int size, Color color) {
    if (!gHasHudFont) {
        ::DrawText(text, x, y, size, color);
        return;
    }
    const float fs = static_cast<float>(size) * kHudFontScale;
    DrawTextEx(gHudFont, text, {static_cast<float>(x), static_cast<float>(y) - fs * 0.08f}, fs,
               kHudFontSpacing, color);
}

int hudMeasure(const char* text, int size) {
    if (!gHasHudFont) {
        return ::MeasureText(text, size);
    }
    const float fs = static_cast<float>(size) * kHudFontScale;
    return static_cast<int>(std::ceil(MeasureTextEx(gHudFont, text, fs, kHudFontSpacing).x));
}

const char* kInstancedVS = R"(
#version 330
in vec3 vertexPosition;
in vec3 vertexNormal;
in mat4 instanceTransform;

uniform mat4 mvp;

out vec3 fragNormal;
out vec3 fragLocalPos;
out vec3 fragLocalNormal;
out vec3 fragWorldPos;

void main()
{
    vec4 worldPos = instanceTransform * vec4(vertexPosition, 1.0);
    fragLocalPos = vertexPosition;
    fragLocalNormal = vertexNormal;
    fragNormal = normalize(mat3(instanceTransform) * vertexNormal);
    fragWorldPos = worldPos.xyz;
    gl_Position = mvp * worldPos;
}
)";

// Shared lighting + fog: a warm key "sun", a cool nebula fill from below, a soft
// fresnel rim so silhouettes separate from the background, and exponential-squared
// distance fog toward the deep-space colour so far objects melt into the skybox.
const char* kInstancedFS = R"(
#version 330
in vec3 fragNormal;
in vec3 fragLocalPos;
in vec3 fragLocalNormal;
in vec3 fragWorldPos;

uniform sampler2D texture0;
uniform vec4 colDiffuse;
uniform vec3 viewPos;
uniform vec3 fogColor;
uniform float fogDensity;
uniform float highlight;   // 0 = normal rock, 1 = currently colliding

out vec4 finalColor;

void main()
{
    vec3 blend = pow(abs(normalize(fragLocalNormal)), vec3(3.0));
    blend /= max(blend.x + blend.y + blend.z, 0.0001);

    vec2 uvX = fragLocalPos.zy * 0.45 + 0.5;
    vec2 uvY = fragLocalPos.xz * 0.45 + 0.5;
    vec2 uvZ = fragLocalPos.xy * 0.45 + 0.5;

    vec3 rockTex = texture(texture0, uvX).rgb * blend.x +
                   texture(texture0, uvY).rgb * blend.y +
                   texture(texture0, uvZ).rgb * blend.z;

    vec3 surface = mix(vec3(0.50), rockTex * 2.2, 0.85) * colDiffuse.rgb;

    vec3 n = normalize(fragNormal);
    vec3 v = normalize(viewPos - fragWorldPos);
    vec3 sunDir = normalize(vec3(0.55, 0.75, 0.40));
    float diff = max(dot(n, sunDir), 0.0);
    float fill = max(dot(n, -sunDir), 0.0);
    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);

    vec3 sunCol = vec3(1.00, 0.95, 0.86);
    vec3 fillCol = vec3(0.30, 0.42, 0.65);
    vec3 lit = surface * (vec3(0.16, 0.19, 0.26) + sunCol * diff * 0.95 + fillCol * fill * 0.45);
    lit += vec3(0.35, 0.55, 0.85) * rim * 0.30;

    // Colliding rocks glow molten instead of turning flat red.
    vec3 hot = vec3(1.00, 0.40, 0.12);
    lit = mix(lit, lit * vec3(1.15, 0.80, 0.66) + hot * 0.06, highlight);
    lit += hot * rim * 0.75 * highlight;

    float d = length(viewPos - fragWorldPos);
    float fog = 1.0 - exp(-pow(d * fogDensity, 2.0));
    finalColor = vec4(mix(lit, fogColor, clamp(fog, 0.0, 1.0)), colDiffuse.a);
}
)";

const char* kSkyboxVS = R"(
#version 330
in vec3 vertexPosition;
uniform mat4 mvp;
out vec3 fragDir;

void main()
{
    fragDir = vertexPosition;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
)";

const char* kSkyboxFS = R"(
#version 330
in vec3 fragDir;
uniform sampler2D texture0;
out vec4 finalColor;

void main()
{
    vec3 d = normalize(fragDir);
    float u = atan(d.z, d.x) * 0.15915494 + 0.5;
    float v = 0.5 - asin(clamp(d.y, -1.0, 1.0)) * 0.31830989;
    finalColor = texture(texture0, vec2(u, v));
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
out vec3 fragWorldPos;

void main()
{
    fragTexCoord = vertexTexCoord;
    fragNormal = normalize(mat3(matModel) * vertexNormal);
    fragWorldPos = (matModel * vec4(vertexPosition, 1.0)).xyz;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
)";

const char* kShipFS = R"(
#version 330
in vec2 fragTexCoord;
in vec3 fragNormal;
in vec3 fragWorldPos;

uniform sampler2D texture0;
uniform vec4 colDiffuse;
uniform vec3 viewPos;
uniform vec3 fogColor;
uniform float fogDensity;

out vec4 finalColor;

void main()
{
    vec4 texel = texture(texture0, fragTexCoord) * colDiffuse;
    vec3 n = normalize(fragNormal);
    vec3 v = normalize(viewPos - fragWorldPos);
    vec3 sunDir = normalize(vec3(0.55, 0.75, 0.40));
    float diff = max(dot(n, sunDir), 0.0);
    float fill = max(dot(n, -sunDir), 0.0);
    vec3 h = normalize(sunDir + v);
    float spec = pow(max(dot(n, h), 0.0), 48.0);
    float rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);

    vec3 lit = texel.rgb * (vec3(0.20, 0.23, 0.30) +
                            vec3(1.00, 0.95, 0.86) * diff * 0.90 +
                            vec3(0.30, 0.42, 0.65) * fill * 0.45);
    lit += vec3(1.0, 0.97, 0.92) * spec * 0.45;
    lit += vec3(0.40, 0.62, 0.95) * rim * 0.35;

    float d = length(viewPos - fragWorldPos);
    float fog = 1.0 - exp(-pow(d * fogDensity, 2.0));
    finalColor = vec4(mix(lit, fogColor, clamp(fog, 0.0, 1.0)), texel.a);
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

// Mipmaps + trilinear/anisotropic filtering: removes the shimmer/sparkle on distant
// rocks and the ship hull when textures are minified.
void smoothTexture(Texture2D& tex) {
    if (tex.id == 0) {
        return;
    }
    GenTextureMipmaps(&tex);
    SetTextureFilter(tex, TEXTURE_FILTER_TRILINEAR);
    SetTextureFilter(tex, TEXTURE_FILTER_ANISOTROPIC_8X);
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
    float shield = 100.0f;
    float invulnTimer = 0.0f;
    float impactTimer = 0.0f;
    float fireCooldown = 0.0f;
    float empCooldown = 0.0f;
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

struct DataCore {
    Vec3 position;
    float radius = 12.0f;
    float spin = 0.0f;
    int planetType = 0;  // 0 = Terran, 1 = Gas Giant, 2 = Cryo Ice
    bool hasRing = false;
    bool collected = false;
};

struct AlienShip {
    Vec3 position;
    Vec3 velocity;
    float yaw = 0.0f;
    float pitch = 0.0f;
    float radius = 7.5f;
    int hp = 3;
    int maxHp = 3;
    float fireCooldown = 1.8f;
    float hitFlash = 0.0f;
    float strafeSign = 1.0f;
    float orbitPhase = 0.0f;
    float preferredDist = 140.0f;
    float speedMult = 1.0f;
    bool alive = true;

    Vector3 forward() const {
        const float cp = std::cos(pitch);
        return {std::sin(yaw) * cp, std::sin(pitch), std::cos(yaw) * cp};
    }
};

struct AlienBolt {
    Vec3 prevPos;
    Vec3 pos;
    Vec3 vel;
    float life = 0.0f;
    float radius = 2.0f;
};

struct EmpWave {
    Vector3 origin{};
    float timer = 0.0f;
    float duration = 0.65f;
    float maxRadius = 165.0f;
    std::vector<AABB> queriedBoxes;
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

void spawnDataCores(std::vector<DataCore>& cores,
                    const SimulationScene& scene,
                    const SimulationConfig& cfg,
                    DistributionMode mode,
                    int count,
                    std::mt19937& rng) {
    cores.clear();
    const Vec3 minB = cfg.worldBounds.min;
    const Vec3 maxB = cfg.worldBounds.max;

    for (int i = 0; i < count; ++i) {
        Vec3 pos;
        if (mode == DistributionMode::Clustered && !scene.clusterHubs.empty()) {
            const Vec3& hub = scene.clusterHubs[static_cast<std::size_t>(i) % scene.clusterHubs.size()];
            std::normal_distribution<float> off(0.0f, cfg.clusterStdDev * 0.9f);
            pos = {
                std::clamp(hub.x + off(rng), minB.x + 60.0f, maxB.x - 60.0f),
                std::clamp(hub.y + off(rng), minB.y + 60.0f, maxB.y - 60.0f),
                std::clamp(hub.z + off(rng), minB.z + 60.0f, maxB.z - 60.0f),
            };
        } else {
            std::uniform_real_distribution<float> dx(minB.x + 120.0f, maxB.x - 120.0f);
            std::uniform_real_distribution<float> dy(minB.y + 120.0f, maxB.y - 120.0f);
            std::uniform_real_distribution<float> dz(minB.z + 120.0f, maxB.z - 120.0f);
            pos = {dx(rng), dy(rng), dz(rng)};
        }
        const int pType = i % 3;
        const bool ringed = (pType == 1 || (pType == 2 && (i % 2 == 1)));
        const float pRadius = (pType == 1) ? 13.5f : 11.5f;
        cores.push_back({pos, pRadius, static_cast<float>(i) * 0.9f, pType, ringed, false});
    }
}

void spawnAlienSquadron(std::vector<AlienShip>& aliens,
                        const SimulationScene& scene,
                        const SimulationConfig& cfg,
                        int wave,
                        int score,
                        std::mt19937& rng) {
    aliens.clear();
    if (wave < 3) {
        return;
    }

    const int bonusFromSkill = score / 12000;
    const int count = std::min(12, 2 + (wave - 3) * 2 + bonusFromSkill);
    const int hp = (wave >= 6) ? 4 : 3;
    const Vec3 minB = cfg.worldBounds.min;
    const Vec3 maxB = cfg.worldBounds.max;

    std::uniform_real_distribution<float> jitterDist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> radDist(320.0f, 640.0f);
    std::uniform_real_distribution<float> yOff(-180.0f, 180.0f);
    std::uniform_real_distribution<float> cdDist(0.9f, 2.2f);
    std::uniform_real_distribution<float> prefDistRange(115.0f, 235.0f);
    std::uniform_real_distribution<float> speedRange(0.86f, 1.18f);

    for (int i = 0; i < count; ++i) {
        const float sectorAngle = (6.283185f * static_cast<float>(i)) / static_cast<float>(count) + jitterDist(rng);
        const float spawnR = radDist(rng);
        Vec3 center{0.0f, 0.0f, 0.0f};
        if (!scene.clusterHubs.empty() && (i % 3 == 0)) {
            center = scene.clusterHubs[static_cast<std::size_t>(i) % scene.clusterHubs.size()];
        }
        const Vec3 pos{
            std::clamp(center.x + std::cos(sectorAngle) * spawnR, minB.x + 70.0f, maxB.x - 70.0f),
            std::clamp(center.y + yOff(rng), minB.y + 70.0f, maxB.y - 70.0f),
            std::clamp(center.z + std::sin(sectorAngle) * spawnR, minB.z + 70.0f, maxB.z - 70.0f),
        };
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        aliens.push_back({
            pos,
            {0.0f, 0.0f, 0.0f},
            0.0f,
            0.0f,
            7.5f,
            hp,
            hp,
            cdDist(rng),
            0.0f,
            sign,
            sectorAngle,
            prefDistRange(rng),
            speedRange(rng),
            true,
        });
    }
}

void drawAlienShipModel(const AlienShip& alien,
                        Model* alienModel,
                        bool hasAlienModel,
                        const Camera3D& camera,
                        const Texture2D& glowTex) {
    const Vector3 fwd = Vector3Normalize(alien.forward());
    const Vector3 left = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
    const Vector3 up = Vector3CrossProduct(fwd, left);
    const Vector3 pos = toRayVec(alien.position);

    if (hasAlienModel && alienModel != nullptr) {
        constexpr float kAlienScale = 1.3f;
        Matrix xform = MatrixIdentity();
        xform.m0 = left.x * kAlienScale;
        xform.m1 = left.y * kAlienScale;
        xform.m2 = left.z * kAlienScale;
        xform.m4 = up.x * kAlienScale;
        xform.m5 = up.y * kAlienScale;
        xform.m6 = up.z * kAlienScale;
        xform.m8 = fwd.x * kAlienScale;
        xform.m9 = fwd.y * kAlienScale;
        xform.m10 = fwd.z * kAlienScale;
        alienModel->transform = xform;
        const Color tint = (alien.hitFlash > 0.0f) ? WHITE : Color{255, 225, 240, 255};
        DrawModel(*alienModel, pos, 1.0f, tint);
        return;
    }

    // Procedural alien saucer-interceptor fallback until custom alien model/skin is registered
    const Color hullCol = (alien.hitFlash > 0.0f) ? WHITE : Color{95, 32, 130, 255};
    const Color wingCol = (alien.hitFlash > 0.0f) ? ORANGE : Color{210, 45, 95, 255};
    const Color domeCol = {85, 255, 135, 255};

    DrawCylinderEx({pos.x, pos.y - 1.5f, pos.z}, {pos.x, pos.y + 1.5f, pos.z}, 7.2f, 5.4f, 10, hullCol);
    DrawSphere({pos.x + up.x * 2.2f, pos.y + up.y * 2.2f, pos.z + up.z * 2.2f}, 2.8f, domeCol);

    const Vector3 nose = Vector3Add(pos, Vector3Scale(fwd, 9.5f));
    const Vector3 tail = Vector3Add(pos, Vector3Scale(fwd, -6.5f));
    const Vector3 lTip = Vector3Add(tail, Vector3Scale(left, 9.0f));
    const Vector3 rTip = Vector3Add(tail, Vector3Scale(left, -9.0f));
    DrawTriangle3D(nose, lTip, rTip, wingCol);
    DrawTriangle3D(nose, rTip, lTip, wingCol);

    BeginBlendMode(BLEND_ADDITIVE);
    DrawBillboard(camera, glowTex, Vector3Add(pos, Vector3Scale(fwd, -6.0f)), 10.0f, {255, 65, 150, 210});
    EndBlendMode();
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
    ship.shield = 100.0f;
    ship.invulnTimer = 0.0f;
    ship.impactTimer = 0.0f;
    ship.fireCooldown = 0.0f;
    ship.empCooldown = 0.0f;
}

void updateShip(PlayerShip& ship,
                const AABB& worldBounds,
                float dt,
                Vector2 mouseDelta,
                bool mouseLookActive) {
    const float turnRate = 1.85f;
    const float pitchRate = 1.45f;
    constexpr float kMouseSens = 0.0026f;

    float turnInput = 0.0f;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT)) {
        ship.yaw += turnRate * dt;
        turnInput -= 1.0f;
    }
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) {
        ship.yaw -= turnRate * dt;
        turnInput += 1.0f;
    }
    if (IsKeyDown(KEY_UP)) {
        ship.pitch = std::clamp(ship.pitch + pitchRate * dt, -1.25f, 1.25f);
    }
    if (IsKeyDown(KEY_DOWN)) {
        ship.pitch = std::clamp(ship.pitch - pitchRate * dt, -1.25f, 1.25f);
    }

    if (mouseLookActive) {
        ship.yaw -= mouseDelta.x * kMouseSens;
        ship.pitch = std::clamp(ship.pitch - mouseDelta.y * kMouseSens, -1.25f, 1.25f);
        turnInput += std::clamp(mouseDelta.x * 0.08f, -1.0f, 1.0f);
        turnInput = std::clamp(turnInput, -1.0f, 1.0f);
    }

    ship.bank += (turnInput * 0.45f - ship.bank) * std::min(1.0f, 8.0f * dt);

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
    if (ship.invulnTimer > 0.0f) {
        ship.invulnTimer = std::max(0.0f, ship.invulnTimer - dt);
    }
    if (ship.fireCooldown > 0.0f) {
        ship.fireCooldown = std::max(0.0f, ship.fireCooldown - dt);
    }
    if (ship.empCooldown > 0.0f) {
        ship.empCooldown = std::max(0.0f, ship.empCooldown - dt);
    }
}

void drawShipModel(const PlayerShip& ship,
                   Model* omenModel,
                   bool hasOmenModel,
                   const Camera3D& camera,
                   const Texture2D& glowTex) {
    const Vector3 fwd = Vector3Normalize(ship.forward());
    const Vector3 baseLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
    const Vector3 baseUp = Vector3CrossProduct(fwd, baseLeft);

    const float cb = std::cos(ship.bank);
    const float sb = std::sin(ship.bank);
    const Vector3 left = Vector3Add(Vector3Scale(baseLeft, cb), Vector3Scale(baseUp, sb));
    const Vector3 up = Vector3CrossProduct(fwd, left);

    if (hasOmenModel && omenModel != nullptr) {
        constexpr float kShipScale = 1.0f;  // native mesh size (~13u wingspan) matches the 7.5u hit radius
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

        const Vector3 thruster = Vector3Add(ship.position, Vector3Scale(fwd, -4.0f));
        BeginBlendMode(BLEND_ADDITIVE);
        if (IsKeyDown(KEY_W)) {
            const Vector3 exhaust = Vector3Add(thruster, Vector3Scale(fwd, -6.0f));
            DrawCylinderEx(thruster, exhaust, 1.7f, 0.15f, 10, {255, 140, 40, 200});
            DrawCylinderEx(thruster, Vector3Add(thruster, Vector3Scale(fwd, -3.6f)), 0.9f, 0.08f, 8, {180, 240, 255, 255});
            DrawBillboard(camera, glowTex, thruster, 10.0f, {120, 210, 255, 200});
        } else {
            DrawBillboard(camera, glowTex, thruster, 5.5f, {90, 170, 255, 130});  // idle engine glow
        }
        EndBlendMode();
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

// Wireframe boxes fade with the same fog curve as the 3D geometry, so the spatial
// structure stays readable up close without a wall of lines in the distance.
Color fadeWithDistance(Color c, const Vec3& center, const Vector3& camPos, float fogDensity) {
    const float dx = center.x - camPos.x;
    const float dy = center.y - camPos.y;
    const float dz = center.z - camPos.z;
    const float k = std::sqrt(dx * dx + dy * dy + dz * dz) * fogDensity * 1.15f;
    const float keep = std::exp(-k * k);
    c.a = static_cast<unsigned char>(static_cast<float>(c.a) * keep);
    return c;
}

void drawOctreeOverlay(const Octree& octree, const Vector3& camPos, float fogDensity) {
    static const Color kDepthColors[8] = {
        {80, 160, 255, 70},
        {80, 220, 220, 85},
        {90, 235, 150, 100},
        {170, 240, 100, 110},
        {255, 215, 80, 120},
        {255, 150, 70, 135},
        {255, 100, 130, 150},
        {240, 90, 220, 165},
    };

    const auto& nodes = octree.nodes();
    std::size_t drawn = 0;
    constexpr std::size_t kMaxBoxes = 1800;

    for (const OctreeNode& node : nodes) {
        if (!node.isLeaf() || node.entryCount == 0) {
            continue;
        }
        const std::size_t colorIdx = std::min<std::size_t>(node.depth, 7);
        const Color c = fadeWithDistance(kDepthColors[colorIdx], node.bounds.center(), camPos, fogDensity);
        if (c.a >= 6) {
            drawWireBox(node.bounds, c);
        }
        if (++drawn >= kMaxBoxes) {
            break;
        }
    }
}

void drawGridOverlay(const AABB& world,
                     std::size_t resolution,
                     const std::vector<Body>& bodies,
                     const Vector3& camPos,
                     float fogDensity) {
    const Vec3 size = world.size();
    const float r = static_cast<float>(resolution);
    const Vec3 cell{size.x / r, size.y / r, size.z / r};

    const std::size_t maxDraw = 1200;
    const std::size_t step = std::max<std::size_t>(1, bodies.size() / maxDraw);
    const Color cellColor{255, 195, 70, 95};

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
        const Color c = fadeWithDistance(cellColor, bMin + cell * 0.5f, camPos, fogDensity);
        if (c.a >= 6) {
            drawWireBox({bMin, bMin + cell}, c);
        }
    }
}

Matrix bodyToTransform(const Body& b, const std::array<Matrix, 64>& rotTable) {
    Matrix m = rotTable[b.id & 63];
    m.m0 *= b.radius;
    m.m1 *= b.radius;
    m.m2 *= b.radius;
    m.m4 *= b.radius;
    m.m5 *= b.radius;
    m.m6 *= b.radius;
    m.m8 *= b.radius;
    m.m9 *= b.radius;
    m.m10 *= b.radius;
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

void drawHudFrame(int x, int y, int w, int h, Color accent, unsigned char bgAlpha = 165) {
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
    DrawRectangle(x + 2, y + 2, w - 4, 30, {16, 26, 46, 150});
    hudText(TextFormat("SOLVER [TAB]: %s", solverName(solver)), x + 12, y + 8, 17, sCol);
    if (paused) {
        DrawRectangle(x + w - 76, y + 6, 66, 20, {200, 60, 60, 210});
        hudText("PAUSED", x + w - 70, y + 9, 13, WHITE);
    }

    // FPS & frame budget bar (against 60 FPS = 16.67 ms)
    const int fps = GetFPS();
    const float frameMs = GetFrameTime() * 1000.0f;
    const Color fpsCol = (fps >= 55) ? GREEN : ((fps >= 30) ? GOLD : RED);
    hudText(TextFormat("FPS %d", fps), x + 12, y + 40, 20, fpsCol);
    hudText(TextFormat("Frame %.2f ms", frameMs), x + 108, y + 43, 15, LIGHTGRAY);
    drawProgressBar(x + 235, y + 45, w - 249, 10, static_cast<float>(fps) / 120.0f, fpsCol, {20, 30, 48, 220});

    // Mode & body count
    hudText(TextFormat("Mode [M]: %s", (distMode == DistributionMode::Clustered ? "Clustered Orbit" : "Uniform Scatter")),
             x + 12, y + 70, 15, RAYWHITE);
    hudText(TextFormat("Bodies [+/-]: %zu", bodyCount), x + 292, y + 70, 15, Color{150, 220, 255, 255});

    // Broad-phase Build vs Query split bar
    const double totalMs = buildMs + queryMs;
    hudText(TextFormat("Broad-Phase: Build %.2f ms  |  Query %.2f ms  |  Total %.2f ms",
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
    hudText(TextFormat("Memory: %.1f KB   |   Units: %zu   |   Active: %zu",
                        static_cast<double>(stats.memoryBytes) / 1024.0,
                        stats.structureUnits,
                        stats.activeUnits),
             x + 12, y + 136, 15, LIGHTGRAY);

    hudText(TextFormat("Candidate Checks: %zu   |   Colliding Pairs: %zu",
                        stats.candidateChecks, pairCount),
             x + 12, y + 162, 15, ORANGE);

    hudText(TextFormat("Cam [F]: %s   |   Grid [V]: %s   |   Hits [H]: %s",
                        chaseCamera ? "Chase" : "Orbit",
                        showWireframes ? "ON" : "OFF",
                        highlightCollisions ? "ON" : "OFF"),
             x + 12, y + 188, 15, Color{170, 210, 245, 255});

    hudText("HUD [C]: Full  |  Mouse [L]  |  Pause [P]  |  Reset [R]",
             x + 12, y + 213, 14, {140, 160, 185, 255});
}

void drawCombatPanel(int screenW,
                     int score,
                     int highScore,
                     int destroyedCount,
                     int activeAliens,
                     int combo,
                     float comboTimer,
                     float fireCooldown,
                     float empCooldown,
                     std::size_t activeBolts) {
    const int w = 264;
    const int h = 166;
    const int x = screenW - w - 16;
    const int y = 16;

    const Color accent = (activeAliens > 0) ? Color{255, 85, 130, 255}
                       : ((combo >= 4) ? Color{255, 195, 65, 255} : Color{90, 225, 255, 255});
    drawHudFrame(x, y, w, h, accent);

    DrawRectangle(x + 2, y + 2, w - 4, 26, {16, 26, 46, 150});
    hudText("TACTICAL COMBAT", x + 12, y + 7, 15, {160, 210, 255, 255});
    const char* hiStr = TextFormat("HI %d", highScore);
    const int hiW = hudMeasure(hiStr, 13);
    hudText(hiStr, x + w - 12 - hiW, y + 8, 13, {195, 210, 235, 220});

    hudText(TextFormat("SCORE  %d", score), x + 12, y + 36, 22, GOLD);
    if (activeAliens > 0) {
        hudText(TextFormat("Blasted: %d  |  Aliens: %d", destroyedCount, activeAliens),
                 x + 12, y + 66, 14, {255, 120, 160, 255});
    } else {
        hudText(TextFormat("Blasted: %d", destroyedCount), x + 12, y + 66, 16, RAYWHITE);
    }

    const Color comboCol = (combo >= 8) ? Color{255, 110, 220, 255}
                         : ((combo >= 4) ? GOLD : Color{110, 240, 255, 255});
    const char* comboStr = TextFormat("x%d", combo);
    const int comboW = hudMeasure(comboStr, 22);
    hudText(comboStr, x + w - 12 - comboW, y + 62, 22, comboCol);

    // Combo decay timer bar (max 2.5s)
    drawProgressBar(x + 12, y + 90, w - 24, 7, comboTimer / 2.5f, comboCol, {20, 30, 48, 220});

    // Blaster cadence readiness bar (max cooldown 0.11s)
    const float readyFrac = 1.0f - std::clamp(fireCooldown / 0.11f, 0.0f, 1.0f);
    hudText(TextFormat("BLASTER %s  |  Bolts: %zu",
                        (fireCooldown <= 0.005f) ? "RDY" : "CYC",
                        activeBolts),
             x + 12, y + 106, 14, LIGHTGRAY);
    drawProgressBar(x + 188, y + 109, w - 200, 8, readyFrac, {90, 245, 255, 255}, {20, 30, 48, 220});

    // EMP shockwave readiness bar (max cooldown 5.5s)
    constexpr float kEmpMaxCd = 5.5f;
    const float empFrac = 1.0f - std::clamp(empCooldown / kEmpMaxCd, 0.0f, 1.0f);
    const bool empReady = (empCooldown <= 0.01f);
    hudText(empReady ? "EMP [X/RMB]: READY" : TextFormat("EMP [X/RMB]: %.1fs", empCooldown),
             x + 12, y + 134, 14, empReady ? Color{90, 255, 210, 255} : GRAY);
    drawProgressBar(x + 168, y + 137, w - 180, 8, empFrac,
                    empReady ? Color{90, 255, 210, 255} : Color{70, 130, 175, 220},
                    {20, 30, 48, 220});
}

void drawCompassTape(const PlayerShip& ship,
                     const SimulationScene& scene,
                     DistributionMode distMode,
                     int screenW,
                     bool chaseCamera,
                     bool paused,
                     bool arcadeMode,
                     int wave,
                     int coresRemaining,
                     int coresTotal) {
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
                const int tw = hudMeasure(label, 12);
                hudText(label, tx - tw / 2, y + 6, 12, (deg == 0) ? GOLD : Color{185, 225, 255, 230});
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
    const int hdgW = hudMeasure(hdgText, 13);
    DrawRectangle(centerX - 34, y + h + 4, 68, 18, {10, 16, 30, 215});
    DrawRectangleLines(centerX - 34, y + h + 4, 68, 18, {75, 115, 170, 190});
    hudText(hdgText, centerX - hdgW / 2, y + h + 7, 13, {175, 235, 255, 255});

    // Mission / Mode pill
    const int collected = coresTotal - coresRemaining;
    const char* modeText = arcadeMode
        ? TextFormat("WAVE %d  |  PLANETS %d/%d  |  ARCADE [G]", wave, collected, coresTotal)
        : "SANDBOX MODE [G]  |  FREE TEST";
    const int mw = hudMeasure(modeText, 14);
    const Color pillBorder = arcadeMode ? GOLD : SKYBLUE;
    DrawRectangle(centerX - mw / 2 - 12, y + h + 28, mw + 24, 22, {12, 20, 36, 210});
    DrawRectangleLines(centerX - mw / 2 - 12, y + h + 28, mw + 24, 22, pillBorder);
    hudText(modeText, centerX - mw / 2, y + h + 32, 14, arcadeMode ? GOLD : SKYBLUE);

    if (!chaseCamera) {
        const char* orbitMsg = "SECTOR ORBIT VIEW [F]";
        const int ow = hudMeasure(orbitMsg, 13);
        DrawRectangle(centerX - ow / 2 - 10, y + h + 54, ow + 20, 20, {20, 35, 65, 210});
        DrawRectangleLines(centerX - ow / 2 - 10, y + h + 54, ow + 20, 20, SKYBLUE);
        hudText(orbitMsg, centerX - ow / 2, y + h + 57, 13, SKYBLUE);
    } else if (paused) {
        const char* pauseMsg = "SIMULATION PAUSED [P]";
        const int pw = hudMeasure(pauseMsg, 13);
        DrawRectangle(centerX - pw / 2 - 10, y + h + 54, pw + 20, 20, {65, 22, 22, 220});
        DrawRectangleLines(centerX - pw / 2 - 10, y + h + 54, pw + 20, 20, RED);
        hudText(pauseMsg, centerX - pw / 2, y + h + 57, 13, WHITE);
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
            hudText(TextFormat("LOCK %.0fu  R%.1f%s", dist, target.radius, isColliding ? " [COL]" : ""),
                     tx + b + 6, ty - 7, 13, isColliding ? ORANGE : lockCol);
        }
    }
}

void drawShipTelemetryPanel(const PlayerShip& ship,
                            const AABB& worldBounds,
                            float nearestHazardDist,
                            bool boosting,
                            bool arcadeMode,
                            std::size_t skinIdx,
                            int screenH) {
    const int w = 296;
    const int h = 156;
    const int x = 16;
    const int y = screenH - h - 16;

    const bool proximityAlert = nearestHazardDist < 28.0f;
    const bool lowShield = arcadeMode && ship.shield <= 35.0f;
    const Color accent = (ship.impactTimer > 0.0f || lowShield) ? RED : (proximityAlert ? ORANGE : SKYBLUE);
    drawHudFrame(x, y, w, h, accent);

    DrawRectangle(x + 2, y + 2, w - 4, 24, {16, 26, 46, 150});
    hudText("SHIP TELEMETRY", x + 12, y + 6, 14, {160, 210, 255, 255});
    if (boosting) {
        DrawRectangle(x + w - 68, y + 5, 58, 18, {255, 145, 40, 215});
        hudText("BOOST", x + w - 61, y + 8, 12, {10, 14, 26, 255});
    } else {
        const ShipSkinInfo& skin = kShipSkins[skinIdx];
        DrawRectangle(x + w - 18, y + 8, 10, 10, skin.badgeColor);
        const char* skinLbl = TextFormat("[K] %s", skin.name);
        const int sw = hudMeasure(skinLbl, 12);
        hudText(skinLbl, x + w - 24 - sw, y + 7, 12, skin.badgeColor);
    }

    // Shield / Hull integrity bar
    const Color shieldCol = !arcadeMode ? Color{110, 225, 255, 255}
                          : ((ship.shield > 60.0f) ? GREEN : ((ship.shield > 30.0f) ? GOLD : RED));
    if (arcadeMode) {
        hudText(TextFormat("SHIELD %3.0f%%", ship.shield), x + 12, y + 32, 16, shieldCol);
        drawProgressBar(x + 128, y + 36, w - 140, 10, ship.shield / 100.0f, shieldCol, {20, 30, 48, 220});
    } else {
        hudText("SHIELD INVULN (SANDBOX)", x + 12, y + 33, 14, shieldCol);
    }

    // Speed readout + thrust gauge
    const float speed = Vector3Length(ship.velocity);
    const Color spdCol = boosting ? ORANGE : Color{110, 235, 255, 255};
    hudText(TextFormat("SPD  %3.0f u/s", speed), x + 12, y + 58, 17, spdCol);
    drawProgressBar(x + 148, y + 62, w - 160, 9, speed / 210.0f, spdCol, {20, 30, 48, 220});

    // Hull hits & proximity status
    const Color hullCol = (ship.impactTimer > 0.0f) ? RED : (proximityAlert ? GOLD : GREEN);
    hudText(TextFormat("Hits: %d", ship.hullHits), x + 12, y + 84, 15,
             (ship.impactTimer > 0.0f) ? RED : RAYWHITE);
    if (nearestHazardDist < 999.0f) {
        hudText(TextFormat("Nearest: %.1fu", nearestHazardDist), x + 138, y + 84, 15, hullCol);
    } else {
        hudText("Nearest: CLEAR", x + 138, y + 84, 15, Color{130, 200, 165, 255});
    }

    // Position & attitude
    const int pitchDeg = static_cast<int>(std::round(ship.pitch * RAD2DEG));
    hudText(TextFormat("POS  %+.0f, %+.0f, %+.0f", ship.position.x, ship.position.y, ship.position.z),
             x + 12, y + 108, 14, LIGHTGRAY);

    const float edgeMargin = 85.0f;
    const bool nearWall =
        ship.position.x < worldBounds.min.x + edgeMargin || ship.position.x > worldBounds.max.x - edgeMargin ||
        ship.position.y < worldBounds.min.y + edgeMargin || ship.position.y > worldBounds.max.y - edgeMargin ||
        ship.position.z < worldBounds.min.z + edgeMargin || ship.position.z > worldBounds.max.z - edgeMargin;

    if (nearWall) {
        hudText("SECTOR BOUNDARY", x + 12, y + 130, 14, ORANGE);
    } else {
        hudText(TextFormat("Pitch: %+d deg   |   Radar: 90u", pitchDeg),
                 x + 12, y + 130, 14, {140, 170, 205, 255});
    }
}

void drawCoreWaypoints(const PlayerShip& ship,
                       const Camera3D& camera,
                       const std::vector<DataCore>& cores,
                       const std::vector<AlienShip>& aliens,
                       int screenW,
                       int screenH) {
    const Vector3 camFwd = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    for (const DataCore& core : cores) {
        if (core.collected) {
            continue;
        }
        const Vector3 cWorld = toRayVec(core.position);
        const Vector3 toCore = Vector3Subtract(cWorld, camera.position);
        if (Vector3DotProduct(toCore, camFwd) <= 0.0f) {
            continue;
        }
        const Vector2 scr = GetWorldToScreen(cWorld, camera);
        if (scr.x < 30.0f || scr.x > static_cast<float>(screenW) - 30.0f ||
            scr.y < 30.0f || scr.y > static_cast<float>(screenH) - 30.0f) {
            continue;
        }
        const float dist = Vector3Distance(ship.position, cWorld);
        DrawCircleLines(static_cast<int>(scr.x), static_cast<int>(scr.y), 13.0f, GOLD);
        hudText(TextFormat("PLANET %.0fu", dist), static_cast<int>(scr.x) + 16,
                 static_cast<int>(scr.y) - 6, 13, GOLD);
    }

    for (const AlienShip& alien : aliens) {
        if (!alien.alive) {
            continue;
        }
        const Vector3 aWorld = toRayVec(alien.position);
        const Vector3 toAlien = Vector3Subtract(aWorld, camera.position);
        if (Vector3DotProduct(toAlien, camFwd) <= 0.0f) {
            continue;
        }
        const Vector2 scr = GetWorldToScreen(aWorld, camera);
        if (scr.x < 30.0f || scr.x > static_cast<float>(screenW) - 30.0f ||
            scr.y < 30.0f || scr.y > static_cast<float>(screenH) - 30.0f) {
            continue;
        }
        const float dist = Vector3Distance(ship.position, aWorld);
        const Color alienCol{255, 75, 135, 235};
        DrawPolyLines({scr.x, scr.y}, 3, 14.0f, 180.0f, alienCol);
        hudText(TextFormat("ALIEN %.0fu [%d/%d]", dist, alien.hp, alien.maxHp),
                 static_cast<int>(scr.x) + 16, static_cast<int>(scr.y) - 6, 13, alienCol);
    }
}

void drawProximityRadar(const PlayerShip& ship,
                        const SimulationScene& scene,
                        const std::vector<DataCore>& cores,
                        const std::vector<AlienShip>& aliens,
                        bool arcadeMode,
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
    hudText("SPATIAL RADAR", x + 12, y + 7, 14, {160, 210, 255, 255});
    const char* contactStr = TextFormat("%zu", shipNearby.size());
    const int contactW = hudMeasure(contactStr, 14);
    hudText(contactStr, x + boxW - 12 - contactW, y + 7, 14, {110, 240, 255, 255});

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

    // Plot uncollected Salvage Planets & Enemy Aliens on radar
    if (arcadeMode) {
        for (const DataCore& core : cores) {
            if (core.collected) {
                continue;
            }
            const float dx = core.position.x - ship.position.x;
            const float dz = core.position.z - ship.position.z;
            const float localRight = dx * rightX + dz * rightZ;
            const float localFwd = dx * fwdX + dz * fwdZ;
            const float len = std::sqrt(localRight * localRight + localFwd * localFwd);
            if (len > 1e-3f) {
                const float rPlot = std::min(scopeRadius - 4.0f, (len / kRadarRange) * scopeRadius);
                const float bx = static_cast<float>(cx) + (localRight / len) * rPlot;
                const float by = static_cast<float>(cy) - (localFwd / len) * rPlot;
                DrawCircle(static_cast<int>(bx), static_cast<int>(by), 3.8f, {255, 225, 75, 255});
                DrawCircleLines(static_cast<int>(bx), static_cast<int>(by), 5.5f, {90, 255, 225, 220});
            }
        }
        for (const AlienShip& alien : aliens) {
            if (!alien.alive) {
                continue;
            }
            const float dx = alien.position.x - ship.position.x;
            const float dz = alien.position.z - ship.position.z;
            const float localRight = dx * rightX + dz * rightZ;
            const float localFwd = dx * fwdX + dz * fwdZ;
            const float len = std::sqrt(localRight * localRight + localFwd * localFwd);
            if (len > 1e-3f) {
                const float rPlot = std::min(scopeRadius - 3.0f, (len / kRadarRange) * scopeRadius);
                const float bx = static_cast<float>(cx) + (localRight / len) * rPlot;
                const float by = static_cast<float>(cy) - (localFwd / len) * rPlot;
                DrawPoly({bx, by}, 3, 4.5f, 180.0f, {255, 65, 135, 255});
            }
        }
    }

    // Center ship triangle
    DrawTriangle(
        {static_cast<float>(cx), static_cast<float>(cy - 5)},
        {static_cast<float>(cx - 4), static_cast<float>(cy + 4)},
        {static_cast<float>(cx + 4), static_cast<float>(cy + 4)},
        WHITE);

    hudText("90u SCOPE  |  FWD UP", x + 22, y + boxH - 20, 12, {135, 165, 200, 255});
}

void drawControlsBar(int screenW, int screenH) {
    const char* text = "Mouse Look | L Cursor | WASD Fly | Q/E Elev | LMB/Space Fire | X/RMB EMP | K Skin | G Mode | R Reset";
    const int textW = hudMeasure(text, 14);
    const int padX = 16;
    const int barW = textW + padX * 2;
    const int barH = 28;
    const int x = screenW / 2 - barW / 2;
    const int y = screenH - barH - 16;

    // Only draw centered bar if it won't collide with the bottom-left and bottom-right panels
    if (x > 322 && (x + barW) < (screenW - 230)) {
        drawHudFrame(x, y, barW, barH, {75, 125, 185, 200}, 190);
        hudText(text, x + padX, y + 7, 14, LIGHTGRAY);
    } else if (screenW > 640) {
        const char* compact = "Mouse Look | L Cursor | WASD Fly | LMB Fire | X EMP | TAB Solver";
        const int cw = hudMeasure(compact, 13);
        const int cx = screenW / 2 - (cw + 20) / 2;
        if (cx > 320 && (cx + cw + 20) < (screenW - 228)) {
            drawHudFrame(cx, y, cw + 20, barH, {75, 125, 185, 200}, 190);
            hudText(compact, cx + 10, y + 7, 13, LIGHTGRAY);
        }
    }
}

}  // namespace

int main() {
    constexpr int screenWidth = 1440;
    constexpr int screenHeight = 900;

    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_WINDOW_RESIZABLE | FLAG_WINDOW_HIGHDPI);
    InitWindow(screenWidth, screenHeight, "CSC 212 - 3D Octree vs Uniform Grid Space Debris Demo");
    {
        // Fit the window inside the monitor (minus menu bar / title bar) so the
        // framebuffer is never clipped or offset on smaller laptop displays.
        const int mon = GetCurrentMonitor();
        const int monW = GetMonitorWidth(mon);
        const int monH = GetMonitorHeight(mon);
        if (monW > 0 && monH > 0) {
            const int fitW = std::min(screenWidth, monW - 40);
            const int fitH = std::min(screenHeight, monH - 110);
            if (fitW != screenWidth || fitH != screenHeight) {
                SetWindowSize(fitW, fitH);
            }
            const Vector2 monPos = GetMonitorPosition(mon);
            SetWindowPosition(static_cast<int>(monPos.x) + (monW - fitW) / 2,
                              static_cast<int>(monPos.y) + std::max(30, (monH - fitH) / 2));
        }
    }

    const std::string fontPath = resolveAssetPath("assets/fonts/anonymous_pro_bold.ttf");
    if (FileExists(fontPath.c_str())) {
        gHudFont = LoadFontEx(fontPath.c_str(), 64, nullptr, 0);
        if (gHudFont.texture.id != 0) {
            GenTextureMipmaps(&gHudFont.texture);
            SetTextureFilter(gHudFont.texture, TEXTURE_FILTER_TRILINEAR);
            gHasHudFont = true;
        }
    }
    rlSetClipPlanes(0.5, 6500.0);
    SetTargetFPS(0);  // Uncapped so broad-phase CPU speed differences show directly in FPS
    DisableCursor();

    SimulationConfig simCfg;
    simCfg.bodyCount = 3000;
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
    bool arcadeMode = true;
    bool gameOver = false;
    bool mouseLocked = true;
    int skipMouseFrames = 2;
    float orbitAngle = 0.0f;
    float orbitElevation = 0.35f;

    std::mt19937 fxRng(777);
    std::vector<BlasterBolt> bolts;
    std::vector<SparkParticle> sparks;
    std::vector<uint32_t> boltCandidates;
    std::vector<uint32_t> empCandidates;
    std::vector<DataCore> dataCores;
    EmpWave empWave;

    int wave = 1;
    int score = 0;
    int highScore = 0;
    int destroyedCount = 0;
    int coresSalvaged = 0;
    int combo = 1;
    float comboTimer = 0.0f;
    float hitMarkerTimer = 0.0f;
    float bannerTimer = 2.6f;
    std::string bannerText = "WAVE 1: FLY INTO CLUSTERS TO SALVAGE PLANETS";
    Color bannerColor = GOLD;

    spawnDataCores(dataCores, scene, simCfg, distMode, 5, fxRng);

    // Precompute 64 deterministic asteroid orientations for zero-trig instancing
    std::array<Matrix, 64> rockRotTable{};
    for (std::size_t i = 0; i < rockRotTable.size(); ++i) {
        const float rx = static_cast<float>((i * 37) % 360) * DEG2RAD;
        const float ry = static_cast<float>((i * 73) % 360) * DEG2RAD;
        const float rz = static_cast<float>((i * 113) % 360) * DEG2RAD;
        rockRotTable[i] = MatrixRotateXYZ({rx, ry, rz});
    }

    // Load sculpted low-poly asteroid mesh & triplanar rock texture
    Model asteroidModel{};
    bool hasAsteroidModel = false;
    Mesh rockMesh{};
    const std::string asteroidObjPath = resolveAssetPath("assets/asteroids/asteroid.obj");
    if (FileExists(asteroidObjPath.c_str())) {
        asteroidModel = LoadModel(asteroidObjPath.c_str());
        if (asteroidModel.meshCount > 0) {
            hasAsteroidModel = true;
            rockMesh = asteroidModel.meshes[0];
        }
    }
    if (!hasAsteroidModel) {
        rockMesh = GenMeshSphere(1.0f, 5, 6);
    }

    Texture2D asteroidTex{};
    const std::string asteroidTexPath = resolveAssetPath("assets/asteroids/asteroid_diffuse.png");
    if (FileExists(asteroidTexPath.c_str())) {
        asteroidTex = LoadTexture(asteroidTexPath.c_str());
        SetTextureWrap(asteroidTex, TEXTURE_WRAP_REPEAT);
        smoothTexture(asteroidTex);
    }

    Shader instShader = LoadShaderFromMemory(kInstancedVS, kInstancedFS);
    instShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(instShader, "mvp");
    instShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocationAttrib(instShader, "instanceTransform");
    const int instViewPosLoc = GetShaderLocation(instShader, "viewPos");
    const int instFogColorLoc = GetShaderLocation(instShader, "fogColor");
    const int instFogDensityLoc = GetShaderLocation(instShader, "fogDensity");
    const int instHighlightLoc = GetShaderLocation(instShader, "highlight");

    Material normalMat = LoadMaterialDefault();
    normalMat.shader = instShader;
    normalMat.maps[MATERIAL_MAP_DIFFUSE].color = {180, 200, 225, 255};
    if (asteroidTex.id != 0) {
        SetMaterialTexture(&normalMat, MATERIAL_MAP_DIFFUSE, asteroidTex);
    }

    Material collideMat = LoadMaterialDefault();
    collideMat.shader = instShader;
    collideMat.maps[MATERIAL_MAP_DIFFUSE].color = {225, 195, 180, 255};  // glow added in shader
    if (asteroidTex.id != 0) {
        SetMaterialTexture(&collideMat, MATERIAL_MAP_DIFFUSE, asteroidTex);
    }

    // Space nebula skybox + additive radial glow sprite for blasters & thruster
    Mesh skyMesh = GenMeshSphere(1.0f, 32, 24);
    Shader skyShader = LoadShaderFromMemory(kSkyboxVS, kSkyboxFS);
    skyShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(skyShader, "mvp");
    Material skyMat = LoadMaterialDefault();
    skyMat.shader = skyShader;
    Texture2D skyTex{};
    const std::string skyPath = resolveAssetPath("assets/space/space_skybox.png");
    if (FileExists(skyPath.c_str())) {
        skyTex = LoadTexture(skyPath.c_str());
        SetTextureWrap(skyTex, TEXTURE_WRAP_REPEAT);
        SetTextureFilter(skyTex, TEXTURE_FILTER_BILINEAR);
        SetMaterialTexture(&skyMat, MATERIAL_MAP_DIFFUSE, skyTex);
    }

    Image glowImg = GenImageGradientRadial(64, 64, 0.0f, WHITE, BLANK);
    Texture2D glowTex = LoadTextureFromImage(glowImg);
    UnloadImage(glowImg);
    SetTextureFilter(glowTex, TEXTURE_FILTER_BILINEAR);

    // Load Omen starfighter model & 5 selectable skins
    Shader shipShader = LoadShaderFromMemory(kShipVS, kShipFS);
    shipShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(shipShader, "mvp");
    shipShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(shipShader, "matModel");
    const int shipViewPosLoc = GetShaderLocation(shipShader, "viewPos");
    const int shipFogColorLoc = GetShaderLocation(shipShader, "fogColor");
    const int shipFogDensityLoc = GetShaderLocation(shipShader, "fogDensity");

    // Deep-space haze colour sampled from the skybox's dark blue, shared by fog & clear colour.
    const Vector3 fogColor{0.035f, 0.050f, 0.095f};
    SetShaderValue(instShader, instFogColorLoc, &fogColor, SHADER_UNIFORM_VEC3);
    SetShaderValue(shipShader, shipFogColorLoc, &fogColor, SHADER_UNIFORM_VEC3);

    // Soft screen-edge vignette that pulls the eye to the centre and blends the HUD into the scene.
    Image vignetteImg = GenImageGradientRadial(256, 256, 0.55f, BLANK, {2, 4, 10, 255});
    Texture2D vignetteTex = LoadTextureFromImage(vignetteImg);
    UnloadImage(vignetteImg);
    SetTextureFilter(vignetteTex, TEXTURE_FILTER_BILINEAR);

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
                    smoothTexture(shipSkinTextures[s]);
                }
            }
            applyShipSkin(omenModel, shipSkinTextures, activeSkin);
        }
    }

    // Planet mesh & 3 procedural textures (Terran, Gas Giant, Ice) for collectables
    Mesh planetMesh = GenMeshSphere(1.0f, 20, 20);
    std::array<Texture2D, 3> planetTextures{};
    std::array<Material, 3> planetMats{};
    const char* planetTexPaths[3] = {
        "assets/planets/planet_terran.png",
        "assets/planets/planet_gas_giant.png",
        "assets/planets/planet_ice.png",
    };
    for (std::size_t i = 0; i < 3; ++i) {
        planetMats[i] = LoadMaterialDefault();
        planetMats[i].shader = shipShader;
        const std::string resolvedPlanetTex = resolveAssetPath(planetTexPaths[i]);
        if (FileExists(resolvedPlanetTex.c_str())) {
            planetTextures[i] = LoadTexture(resolvedPlanetTex.c_str());
            SetTextureWrap(planetTextures[i], TEXTURE_WRAP_REPEAT);
            smoothTexture(planetTextures[i]);
            SetMaterialTexture(&planetMats[i], MATERIAL_MAP_DIFFUSE, planetTextures[i]);
        }
    }

    // Optional drop-in Alien NPC 3D model + skin (assets/alien/alien.obj + alien_skin.png)
    Model alienModel{};
    bool hasAlienModel = false;
    Texture2D alienSkinTex{};
    const std::string resolvedAlienObj = resolveAssetPath("assets/alien/alien.obj");
    if (FileExists(resolvedAlienObj.c_str())) {
        alienModel = LoadModel(resolvedAlienObj.c_str());
        if (alienModel.meshCount > 0) {
            hasAlienModel = true;
            for (int m = 0; m < alienModel.materialCount; ++m) {
                alienModel.materials[m].shader = shipShader;
            }
            const std::string resolvedAlienTex = resolveAssetPath("assets/alien/alien_skin.png");
            if (FileExists(resolvedAlienTex.c_str())) {
                alienSkinTex = LoadTexture(resolvedAlienTex.c_str());
                smoothTexture(alienSkinTex);
                for (int m = 0; m < alienModel.materialCount; ++m) {
                    SetMaterialTexture(&alienModel.materials[m], MATERIAL_MAP_DIFFUSE, alienSkinTex);
                }
            }
        }
    }

    std::vector<AlienShip> aliens;
    std::vector<AlienBolt> alienBolts;
    std::vector<uint32_t> alienAvoidCandidates;
    int aliensDestroyed = 0;

    std::vector<Matrix> normalTransforms;
    std::vector<Matrix> collideTransforms;
    std::vector<uint8_t> collidingFlags;
    std::vector<CollisionPair> pairs;
    std::vector<uint32_t> shipNearby;
    std::vector<uint32_t> aimCandidates;

    Camera3D camera{};
    camera.up = {0.0f, 1.0f, 0.0f};
    bool snapCamera = true;          // jump straight to the chase position on first frame / reset
    Vector3 camFwdSmooth{0.0f, 0.0f, 1.0f};
    float camBackSmooth = 60.0f;
    bool prevChaseCamera = chaseCamera;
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
            alienBolts.clear();
            aliens.clear();
            sparks.clear();
            empWave.timer = 0.0f;
            resetShip(ship, scene);
            snapCamera = true;
            spawnDataCores(dataCores, scene, simCfg, distMode, std::min(10, 4 + wave), fxRng);
            if (arcadeMode && wave >= 3) {
                spawnAlienSquadron(aliens, scene, simCfg, wave, score, fxRng);
            }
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
        if (IsKeyPressed(KEY_L)) {
            mouseLocked = !mouseLocked;
            if (mouseLocked) {
                DisableCursor();
                skipMouseFrames = 2;
            } else {
                EnableCursor();
            }
        }
        if (IsKeyPressed(KEY_G)) {
            arcadeMode = !arcadeMode;
            if (!arcadeMode && gameOver) {
                gameOver = false;
                ship.shield = 100.0f;
            }
            bannerText = arcadeMode ? TextFormat("ARCADE MODE — WAVE %d", wave)
                                    : "SANDBOX MODE — INVULNERABLE";
            bannerColor = arcadeMode ? GOLD : SKYBLUE;
            bannerTimer = 2.0f;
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
            wave = 1;
            if (arcadeMode) {
                simCfg.bodyCount = 3000;
            }
            scene = generateScene(simCfg, distMode);
            bolts.clear();
            alienBolts.clear();
            aliens.clear();
            sparks.clear();
            empWave.timer = 0.0f;
            resetShip(ship, scene);
            snapCamera = true;
            ship.hullHits = 0;
            score = 0;
            destroyedCount = 0;
            aliensDestroyed = 0;
            coresSalvaged = 0;
            combo = 1;
            comboTimer = 0.0f;
            gameOver = false;
            spawnDataCores(dataCores, scene, simCfg, distMode, 5, fxRng);
            bannerText = arcadeMode ? "WAVE 1: FLY INTO CLUSTERS TO SALVAGE PLANETS" : "SANDBOX RESET";
            bannerColor = arcadeMode ? GOLD : SKYBLUE;
            bannerTimer = 2.4f;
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

        Vector2 mouseDelta = {0.0f, 0.0f};
        if (mouseLocked) {
            if (skipMouseFrames > 0) {
                --skipMouseFrames;
                (void)GetMouseDelta();
            } else {
                mouseDelta = GetMouseDelta();
                mouseDelta.x = std::clamp(mouseDelta.x, -120.0f, 120.0f);
                mouseDelta.y = std::clamp(mouseDelta.y, -120.0f, 120.0f);
            }
        }

        // Simulation step
        if (!paused && !gameOver) {
            stepSimulation(scene, simCfg, dt);
        }
        if (!gameOver) {
            updateShip(ship, simCfg.worldBounds, dt, mouseDelta, mouseLocked && chaseCamera);
        }

        if (comboTimer > 0.0f) {
            comboTimer -= dt;
            if (comboTimer <= 0.0f) {
                combo = 1;
            }
        }
        if (hitMarkerTimer > 0.0f) {
            hitMarkerTimer = std::max(0.0f, hitMarkerTimer - dt);
        }
        if (bannerTimer > 0.0f) {
            bannerTimer = std::max(0.0f, bannerTimer - dt);
        }
        if (empWave.timer > 0.0f) {
            empWave.timer = std::max(0.0f, empWave.timer - dt);
        }

        // Fire twin wing-tip plasma bolts (Space or Left Mouse Button)
        if (!gameOver &&
            (IsKeyDown(KEY_SPACE) || IsMouseButtonDown(MOUSE_BUTTON_LEFT)) &&
            ship.fireCooldown <= 0.0f && chaseCamera) {
            const Vector3 fwd = ship.forward();
            const Vector3 right = Vector3Normalize(ship.right());
            const Vector3 aimPoint = Vector3Add(ship.position, Vector3Scale(fwd, 240.0f));
            const Vector3 shipTail = Vector3Add(ship.position, Vector3Scale(fwd, -3.0f));

            for (int side : {-1, 1}) {
                const Vector3 muzzle = Vector3Add(shipTail, Vector3Scale(right, static_cast<float>(side) * 5.6f));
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
            int hitAlienIdx = -1;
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
            if (arcadeMode) {
                for (std::size_t aIdx = 0; aIdx < aliens.size(); ++aIdx) {
                    const AlienShip& alien = aliens[aIdx];
                    if (!alien.alive) {
                        continue;
                    }
                    if (segmentHitsSphere(bolt.prevPos, bolt.pos, alien.position, alien.radius + bolt.radius)) {
                        const float dSq = Vec3::distanceSq(bolt.prevPos, alien.position);
                        if (dSq < bestDistSq) {
                            bestDistSq = dSq;
                            hitAlienIdx = static_cast<int>(aIdx);
                        }
                    }
                }
            }

            if (hitAlienIdx >= 0) {
                AlienShip& alien = aliens[static_cast<std::size_t>(hitAlienIdx)];
                alien.hp -= 1;
                alien.hitFlash = 0.18f;
                hitMarkerTimer = 0.16f;
                spawnExplosionSparks(sparks, alien.position, fxRng, alien.hp <= 0 ? 28 : 12);
                if (alien.hp <= 0) {
                    alien.alive = false;
                    score += 350 * combo;
                    combo = std::min(16, combo + 1);
                    comboTimer = 2.8f;
                    ++aliensDestroyed;
                }

                bolts[i] = bolts.back();
                bolts.pop_back();
                continue;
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
            if (arcadeMode && ship.invulnTimer <= 0.0f && !gameOver) {
                ship.shield = std::max(0.0f, ship.shield - 20.0f);
                ship.invulnTimer = 0.75f;
                if (ship.shield <= 0.0f) {
                    gameOver = true;
                }
            }
        }

        // EMP / Repulsor Shockwave (X or Right Mouse Button) powered by active spatial query
        if (!gameOver && (IsKeyPressed(KEY_X) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) &&
            ship.empCooldown <= 0.0f) {
            ship.empCooldown = 5.5f;
            empWave.origin = ship.position;
            empWave.timer = empWave.duration;
            empWave.queriedBoxes.clear();

            const Vec3 empExt{empWave.maxRadius, empWave.maxRadius, empWave.maxRadius};
            const AABB empBox{shipPos - empExt, shipPos + empExt};
            queryActiveRegion(solver, empBox, octree, grid32, grid64, scene.bodies, empCandidates);

            int repelled = 0;
            for (uint32_t idx : empCandidates) {
                Body& b = scene.bodies[idx];
                const Vec3 away = b.position - shipPos;
                const float dSq = away.lengthSq();
                if (dSq <= empWave.maxRadius * empWave.maxRadius && dSq > 1e-4f) {
                    const Vec3 dir = away / std::sqrt(dSq);
                    b.velocity += dir * 195.0f;
                    ++repelled;
                }
            }
            int aliensShocked = 0;
            if (arcadeMode) {
                for (AlienShip& alien : aliens) {
                    if (!alien.alive) {
                        continue;
                    }
                    const Vec3 away = alien.position - shipPos;
                    const float dSq = away.lengthSq();
                    if (dSq <= empWave.maxRadius * empWave.maxRadius && dSq > 1e-4f) {
                        const Vec3 dir = away / std::sqrt(dSq);
                        alien.velocity += dir * 185.0f;
                        alien.hp -= 1;
                        alien.hitFlash = 0.25f;
                        ++aliensShocked;
                        if (alien.hp <= 0) {
                            alien.alive = false;
                            spawnExplosionSparks(sparks, alien.position, fxRng, 26);
                            score += 350 * combo;
                            combo = std::min(16, combo + 1);
                            comboTimer = 2.8f;
                            ++aliensDestroyed;
                        }
                    }
                }
            }
            if (repelled > 0 || aliensShocked > 0) {
                score += std::min(1500, repelled * 10 + aliensShocked * 150);
                highScore = std::max(highScore, score);
            }

            // Capture spatial query boxes to visualize spatial pruning during the pulse
            if (solver == SolverKind::OctreeMode) {
                for (const OctreeNode& node : octree.nodes()) {
                    if (node.isLeaf() && node.entryCount > 0 && node.bounds.intersects(empBox)) {
                        empWave.queriedBoxes.push_back(node.bounds);
                        if (empWave.queriedBoxes.size() >= 350) break;
                    }
                }
            } else if (solver == SolverKind::Grid32Mode || solver == SolverKind::Grid64Mode) {
                const std::size_t res = (solver == SolverKind::Grid32Mode) ? 32 : 64;
                const Vec3 wSize = simCfg.worldBounds.size();
                const Vec3 cell{wSize.x / res, wSize.y / res, wSize.z / res};
                const int minX = std::clamp(static_cast<int>(std::floor((empBox.min.x - simCfg.worldBounds.min.x) / cell.x)), 0, static_cast<int>(res) - 1);
                const int maxX = std::clamp(static_cast<int>(std::floor((empBox.max.x - simCfg.worldBounds.min.x) / cell.x)), 0, static_cast<int>(res) - 1);
                const int minY = std::clamp(static_cast<int>(std::floor((empBox.min.y - simCfg.worldBounds.min.y) / cell.y)), 0, static_cast<int>(res) - 1);
                const int maxY = std::clamp(static_cast<int>(std::floor((empBox.max.y - simCfg.worldBounds.min.y) / cell.y)), 0, static_cast<int>(res) - 1);
                const int minZ = std::clamp(static_cast<int>(std::floor((empBox.min.z - simCfg.worldBounds.min.z) / cell.z)), 0, static_cast<int>(res) - 1);
                const int maxZ = std::clamp(static_cast<int>(std::floor((empBox.max.z - simCfg.worldBounds.min.z) / cell.z)), 0, static_cast<int>(res) - 1);
                for (int iz = minZ; iz <= maxZ && empWave.queriedBoxes.size() < 350; ++iz) {
                    for (int iy = minY; iy <= maxY && empWave.queriedBoxes.size() < 350; ++iy) {
                        for (int ix = minX; ix <= maxX && empWave.queriedBoxes.size() < 350; ++ix) {
                            const Vec3 bMin{simCfg.worldBounds.min.x + ix * cell.x,
                                            simCfg.worldBounds.min.y + iy * cell.y,
                                            simCfg.worldBounds.min.z + iz * cell.z};
                            empWave.queriedBoxes.push_back({bMin, bMin + cell});
                        }
                    }
                }
            }
            if (aliensShocked > 0) {
                bannerText = TextFormat("EMP SHOCKWAVE — %d ASTEROIDS, %d ALIENS HIT", repelled, aliensShocked);
            } else {
                bannerText = TextFormat("EMP SHOCKWAVE — %d ASTEROIDS REPELLED", repelled);
            }
            bannerColor = {90, 255, 220, 255};
            bannerTimer = 1.6f;
        }

        // Update Enemy NPC Alien Squadron & Plasma Bolts (Wave 3+ in Arcade Mode)
        int activeAliens = 0;
        if (arcadeMode && !paused && !gameOver) {
            const float alienMaxSpeed = std::min(155.0f, 92.0f + static_cast<float>(wave) * 6.0f);
            std::uniform_real_distribution<float> alienFireDelay(1.5f, 2.2f);
            for (std::size_t aIdx = 0; aIdx < aliens.size(); ++aIdx) {
                AlienShip& alien = aliens[aIdx];
                if (!alien.alive) {
                    continue;
                }
                ++activeAliens;
                alien.hitFlash = std::max(0.0f, alien.hitFlash - dt);
                alien.fireCooldown = std::max(0.0f, alien.fireCooldown - dt);
                alien.orbitPhase += dt * (0.42f * alien.strafeSign);

                const Vec3 toPlayer = shipPos - alien.position;
                const float distSq = toPlayer.lengthSq();
                const float dist = std::sqrt(std::max(distSq, 1e-4f));
                const Vec3 dirToPlayer = toPlayer / dist;

                // Each interceptor targets its own 3D flanking arc around the player
                const Vec3 flankOffset{
                    std::cos(alien.orbitPhase) * alien.preferredDist,
                    std::sin(alien.orbitPhase * 1.6f) * (alien.preferredDist * 0.42f),
                    std::sin(alien.orbitPhase) * alien.preferredDist,
                };
                const Vec3 flankTarget{
                    std::clamp(shipPos.x + flankOffset.x, simCfg.worldBounds.min.x + 40.0f, simCfg.worldBounds.max.x - 40.0f),
                    std::clamp(shipPos.y + flankOffset.y, simCfg.worldBounds.min.y + 40.0f, simCfg.worldBounds.max.y - 40.0f),
                    std::clamp(shipPos.z + flankOffset.z, simCfg.worldBounds.min.z + 40.0f, simCfg.worldBounds.max.z - 40.0f),
                };
                Vec3 toFlank = flankTarget - alien.position;
                const float flankDist = std::sqrt(toFlank.lengthSq());
                const float tangentScale = (flankDist < 65.0f) ? 0.65f : 0.25f;
                const Vec3 tangentDir{
                    -std::sin(alien.orbitPhase) * alien.strafeSign,
                    0.0f,
                    std::cos(alien.orbitPhase) * alien.strafeSign,
                };
                Vec3 desiredDir = ((flankDist > 1e-4f) ? (toFlank / flankDist) : Vec3{0.0f, 0.0f, 0.0f}) +
                                  tangentDir * tangentScale;

                // Boids-style alien-vs-alien separation so squadmates never stack or fly in lockstep
                constexpr float kAlienSepRadius = 85.0f;
                for (std::size_t otherIdx = 0; otherIdx < aliens.size(); ++otherIdx) {
                    if (otherIdx == aIdx || !aliens[otherIdx].alive) {
                        continue;
                    }
                    const Vec3 diff = alien.position - aliens[otherIdx].position;
                    const float sepSq = diff.lengthSq();
                    if (sepSq < kAlienSepRadius * kAlienSepRadius) {
                        if (sepSq > 1e-4f) {
                            const float sepD = std::sqrt(sepSq);
                            const float strength = (kAlienSepRadius - sepD) / kAlienSepRadius;
                            desiredDir += (diff / sepD) * (strength * 3.2f);
                        } else {
                            desiredDir += {alien.strafeSign, 0.4f, -alien.strafeSign};
                        }
                    }
                }

                // Query nearby asteroids via active CSC 212 spatial index for obstacle avoidance
                const Vec3 avoidExt{28.0f, 28.0f, 28.0f};
                queryActiveRegion(solver, {alien.position - avoidExt, alien.position + avoidExt},
                                  octree, grid32, grid64, scene.bodies, alienAvoidCandidates);
                for (uint32_t idx : alienAvoidCandidates) {
                    const Body& b = scene.bodies[idx];
                    const Vec3 away = alien.position - b.position;
                    const float safeR = alien.radius + b.radius + 14.0f;
                    const float bDistSq = away.lengthSq();
                    if (bDistSq < safeR * safeR && bDistSq > 1e-4f) {
                        desiredDir += (away / std::sqrt(bDistSq)) * 1.8f;
                    }
                }

                const float desLenSq = desiredDir.lengthSq();
                if (desLenSq > 1e-4f) {
                    desiredDir = desiredDir / std::sqrt(desLenSq);
                }
                const Vec3 desiredVel = desiredDir * (alienMaxSpeed * alien.speedMult);
                alien.velocity += (desiredVel - alien.velocity) * std::min(1.0f, 3.0f * dt);
                alien.position += alien.velocity * dt;

                alien.position.x = std::clamp(alien.position.x,
                                              simCfg.worldBounds.min.x + alien.radius,
                                              simCfg.worldBounds.max.x - alien.radius);
                alien.position.y = std::clamp(alien.position.y,
                                              simCfg.worldBounds.min.y + alien.radius,
                                              simCfg.worldBounds.max.y - alien.radius);
                alien.position.z = std::clamp(alien.position.z,
                                              simCfg.worldBounds.min.z + alien.radius,
                                              simCfg.worldBounds.max.z - alien.radius);

                const float targetYaw = std::atan2(dirToPlayer.x, dirToPlayer.z);
                const float yawDiff = std::atan2(std::sin(targetYaw - alien.yaw), std::cos(targetYaw - alien.yaw));
                alien.yaw += yawDiff * std::min(1.0f, 4.5f * dt);
                const float targetPitch = std::asin(std::clamp(dirToPlayer.y, -0.92f, 0.92f));
                alien.pitch += (targetPitch - alien.pitch) * std::min(1.0f, 4.5f * dt);

                if (alien.fireCooldown <= 0.0f && dist <= 460.0f) {
                    const Vec3 alienFwd = toVec3(alien.forward());
                    if (Vec3::dot(alienFwd, dirToPlayer) > 0.55f) {
                        const Vec3 muzzle = alien.position + dirToPlayer * (alien.radius + 2.0f);
                        alienBolts.push_back({muzzle, muzzle, dirToPlayer * 310.0f, 2.4f, 2.0f});
                        alien.fireCooldown = alienFireDelay(fxRng);
                    }
                }
            }

            for (std::size_t i = 0; i < alienBolts.size();) {
                AlienBolt& ab = alienBolts[i];
                ab.prevPos = ab.pos;
                ab.pos += ab.vel * dt;
                ab.life -= dt;
                if (ab.life <= 0.0f || !simCfg.worldBounds.containsPoint(ab.pos)) {
                    alienBolts[i] = alienBolts.back();
                    alienBolts.pop_back();
                    continue;
                }
                if (segmentHitsSphere(ab.prevPos, ab.pos, shipPos, ship.radius + ab.radius)) {
                    spawnExplosionSparks(sparks, shipPos, fxRng, 12);
                    if (ship.invulnTimer <= 0.0f) {
                        ship.shield = std::max(0.0f, ship.shield - 12.0f);
                        ship.invulnTimer = 0.55f;
                        ship.impactTimer = 0.35f;
                        if (ship.shield <= 0.0f) {
                            gameOver = true;
                        }
                    }
                    alienBolts[i] = alienBolts.back();
                    alienBolts.pop_back();
                    continue;
                }
                ++i;
            }
        } else if (arcadeMode) {
            for (const AlienShip& alien : aliens) {
                if (alien.alive) {
                    ++activeAliens;
                }
            }
        }

        // Update & collect Salvage Planets in Arcade Mode
        int coresRemaining = 0;
        if (arcadeMode && !gameOver) {
            for (DataCore& core : dataCores) {
                core.spin += dt * 1.4f;
                if (core.collected) {
                    continue;
                }
                const float collectR = ship.radius + core.radius + 3.0f;
                if (Vec3::distanceSq(shipPos, core.position) <= collectR * collectR) {
                    core.collected = true;
                    ++coresSalvaged;
                    score += 500 * wave;
                    ship.shield = std::min(100.0f, ship.shield + 20.0f);
                    spawnExplosionSparks(sparks, core.position, fxRng, 22);
                    bannerText = TextFormat("PLANET SALVAGED! +%d  (+20%% SHIELD)", 500 * wave);
                    bannerColor = GOLD;
                    bannerTimer = 1.8f;
                } else {
                    ++coresRemaining;
                }
            }

            if (coresRemaining == 0 && !dataCores.empty()) {
                ++wave;
                ship.shield = std::min(100.0f, ship.shield + 35.0f);
                simCfg.bodyCount = std::min<std::size_t>(18000, 3000 + static_cast<std::size_t>(wave - 1) * 2500);
                scene = generateScene(simCfg, distMode);
                const int nextCores = std::min(10, 4 + wave);
                spawnDataCores(dataCores, scene, simCfg, distMode, nextCores, fxRng);
                alienBolts.clear();
                spawnAlienSquadron(aliens, scene, simCfg, wave, score, fxRng);
                activeAliens = static_cast<int>(aliens.size());
                coresRemaining = nextCores;
                if (wave >= 3 && !aliens.empty()) {
                    bannerText = TextFormat("WAVE %d — %zu ASTEROIDS  |  %zu ALIEN INTERCEPTORS INBOUND!",
                                            wave, simCfg.bodyCount, aliens.size());
                    bannerColor = {255, 110, 145, 255};
                } else {
                    bannerText = TextFormat("WAVE %d — %zu ASTEROIDS IN SECTOR!", wave, simCfg.bodyCount);
                    bannerColor = {90, 245, 255, 255};
                }
                bannerTimer = 2.8f;
            }
        }
        highScore = std::max(highScore, score);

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
            const Matrix m = bodyToTransform(scene.bodies[i], rockRotTable);
            if (collidingFlags[i]) {
                collideTransforms.push_back(m);
            } else {
                normalTransforms.push_back(m);
            }
        }

        // Camera update
        const float targetFov = (chaseCamera && shiftHeld && IsKeyDown(KEY_W)) ? 63.0f : 55.0f;
        camera.fovy += (targetFov - camera.fovy) * std::min(1.0f, 6.0f * dt);

        if (chaseCamera != prevChaseCamera) {
            snapCamera = true;
            prevChaseCamera = chaseCamera;
        }

        if (chaseCamera) {
            // Ease the camera's heading toward the ship's heading (critically damped),
            // while keeping it rigidly attached to the ship's position. Turns and mouse
            // input feel fluid, but the ship never drifts around the frame at speed.
            const Vector3 shipFwd = Vector3Normalize(ship.forward());
            if (snapCamera) {
                camFwdSmooth = shipFwd;
            } else {
                const float follow = 1.0f - std::exp(-7.5f * dt);
                camFwdSmooth = Vector3Normalize(Vector3Lerp(camFwdSmooth, shipFwd, follow));
            }
            const Vector3 fwd = camFwdSmooth;
            const Vector3 baseLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
            const Vector3 baseUp = Vector3CrossProduct(fwd, baseLeft);

            // Pull back slightly as speed builds for a sense of acceleration.
            const float speed = Vector3Length(ship.velocity);
            const float targetBack = 60.0f + std::min(speed, 320.0f) * 0.035f;
            camBackSmooth = snapCamera ? targetBack
                                       : camBackSmooth + (targetBack - camBackSmooth) * (1.0f - std::exp(-3.0f * dt));

            camera.position = Vector3Add(
                ship.position,
                Vector3Add(Vector3Scale(fwd, -camBackSmooth), Vector3Scale(baseUp, 17.0f)));
            camera.target = Vector3Add(ship.position, Vector3Scale(fwd, 70.0f));
            camera.up = {0.0f, 1.0f, 0.0f};
            snapCamera = false;
        } else {
            snapCamera = false;
            if (mouseLocked) {
                orbitAngle += mouseDelta.x * 0.004f;
                orbitElevation = std::clamp(orbitElevation + mouseDelta.y * 0.004f, -1.15f, 1.15f);
            } else {
                orbitAngle += dt * 0.14f;
            }
            const float ce = std::cos(orbitElevation);
            camera.position = {
                std::cos(orbitAngle) * ce * 1500.0f,
                std::sin(orbitElevation) * 1500.0f,
                std::sin(orbitAngle) * ce * 1500.0f,
            };
            camera.target = {0.0f, 0.0f, 0.0f};
        }

        // Render
        BeginDrawing();
        ClearBackground({9, 13, 24, 255});

        // Fog: denser in the close chase view, much thinner in the far sector-orbit view.
        const float fogDensity = chaseCamera ? (1.0f / 1150.0f) : (1.0f / 3400.0f);
        SetShaderValue(instShader, instViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(instShader, instFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(shipShader, shipViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(shipShader, shipFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);

        BeginMode3D(camera);

        if (skyTex.id != 0) {
            rlDisableDepthMask();
            rlDisableBackfaceCulling();
            const Matrix skyXform = MatrixMultiply(
                MatrixScale(150.0f, 150.0f, 150.0f),
                MatrixTranslate(camera.position.x, camera.position.y, camera.position.z));
            DrawMesh(skyMesh, skyMat, skyXform);
            rlEnableBackfaceCulling();
            rlEnableDepthMask();
        }

        const float hlOff = 0.0f;
        const float hlOn = 1.0f;
        if (!normalTransforms.empty()) {
            SetShaderValue(instShader, instHighlightLoc, &hlOff, SHADER_UNIFORM_FLOAT);
            DrawMeshInstanced(rockMesh, normalMat, normalTransforms.data(),
                              static_cast<int>(normalTransforms.size()));
        }
        if (!collideTransforms.empty()) {
            SetShaderValue(instShader, instHighlightLoc, &hlOn, SHADER_UNIFORM_FLOAT);
            DrawMeshInstanced(rockMesh, collideMat, collideTransforms.data(),
                              static_cast<int>(collideTransforms.size()));
        }

        // Draw additive-glowing plasma bolts & sparks
        if (!bolts.empty() || !sparks.empty()) {
            BeginBlendMode(BLEND_ADDITIVE);
            for (const BlasterBolt& bolt : bolts) {
                const Vector3 tail = toRayVec(bolt.prevPos);
                const Vector3 head = toRayVec(bolt.pos);
                DrawCylinderEx(tail, head, 1.55f, 1.55f, 6, {45, 195, 255, 185});
                DrawCylinderEx(tail, head, 0.65f, 0.65f, 6, {225, 252, 255, 255});
                DrawBillboard(camera, glowTex, head, 8.5f, {90, 235, 255, 225});
            }
            for (const SparkParticle& sp : sparks) {
                const float alpha = std::clamp(sp.life / sp.maxLife, 0.0f, 1.0f);
                Color c = sp.color;
                c.a = static_cast<unsigned char>(alpha * 255.0f);
                DrawBillboard(camera, glowTex, sp.pos, 4.5f * alpha + 1.0f, c);
            }
            EndBlendMode();
        }

        drawShipModel(ship, &omenModel, hasOmenModel, camera, glowTex);

        // Draw Salvage Planets & Enemy Alien Ships + Bolts in Arcade Mode
        if (arcadeMode) {
            for (const DataCore& core : dataCores) {
                if (core.collected) {
                    continue;
                }
                const Vector3 cPos = toRayVec(core.position);
                const std::size_t typeIdx = static_cast<std::size_t>(std::clamp(core.planetType, 0, 2));
                const Matrix planetXform = MatrixMultiply(
                    MatrixMultiply(MatrixScale(core.radius, core.radius, core.radius),
                                   MatrixRotateXYZ({0.18f, core.spin * 0.65f, 0.12f})),
                    MatrixTranslate(cPos.x, cPos.y, cPos.z));
                DrawMesh(planetMesh, planetMats[typeIdx], planetXform);

                if (core.hasRing) {
                    const Color ringCol = (typeIdx == 1) ? Color{235, 200, 140, 175}
                                                         : Color{150, 230, 255, 175};
                    DrawCircle3D(cPos, core.radius * 1.48f, {0.25f, 1.0f, 0.2f}, 68.0f, ringCol);
                    DrawCircle3D(cPos, core.radius * 1.72f, {0.25f, 1.0f, 0.2f}, 68.0f,
                                 {ringCol.r, ringCol.g, ringCol.b, 110});
                }

                const Color haloCol = (typeIdx == 0)
                                          ? Color{110, 210, 255, 130}
                                          : ((typeIdx == 1) ? Color{255, 195, 100, 135}
                                                            : Color{150, 240, 255, 135});
                DrawLine3D({cPos.x, cPos.y - 38.0f, cPos.z}, {cPos.x, cPos.y + 38.0f, cPos.z},
                           {haloCol.r, haloCol.g, haloCol.b, 95});
                BeginBlendMode(BLEND_ADDITIVE);
                DrawBillboard(camera, glowTex, cPos, core.radius * 3.1f, haloCol);
                EndBlendMode();
            }

            for (const AlienShip& alien : aliens) {
                if (alien.alive) {
                    drawAlienShipModel(alien, &alienModel, hasAlienModel, camera, glowTex);
                }
            }

            if (!alienBolts.empty()) {
                BeginBlendMode(BLEND_ADDITIVE);
                for (const AlienBolt& ab : alienBolts) {
                    const Vector3 tail = toRayVec(ab.prevPos);
                    const Vector3 head = toRayVec(ab.pos);
                    DrawCylinderEx(tail, head, 1.65f, 1.65f, 6, {255, 50, 110, 195});
                    DrawCylinderEx(tail, head, 0.70f, 0.70f, 6, {255, 205, 225, 255});
                    DrawBillboard(camera, glowTex, head, 9.5f, {255, 65, 125, 225});
                }
                EndBlendMode();
            }
        }

        // Draw EMP shockwave & queried spatial boxes
        if (empWave.timer > 0.0f) {
            const float progress = 1.0f - (empWave.timer / empWave.duration);
            const float curR = 12.0f + progress * empWave.maxRadius;
            const unsigned char alpha = static_cast<unsigned char>((1.0f - progress) * 230.0f);
            DrawSphereWires(empWave.origin, curR, 8, 12, {90, 255, 225, alpha});
            BeginBlendMode(BLEND_ADDITIVE);
            DrawBillboard(camera, glowTex, empWave.origin, curR * 1.1f, {70, 220, 255, static_cast<unsigned char>(alpha / 2)});
            EndBlendMode();
            for (const AABB& box : empWave.queriedBoxes) {
                drawWireBox(box, {90, 255, 225, static_cast<unsigned char>(alpha * 0.7f)});
            }
        }

        if (lockedIdx >= 0) {
            drawWireBox(scene.bodies[static_cast<std::size_t>(lockedIdx)].bounds(), {90, 255, 170, 230});
        }

        if (showWireframes) {
            drawWireBox(simCfg.worldBounds, {60, 80, 120, 120});
            if (solver == SolverKind::OctreeMode) {
                drawOctreeOverlay(octree, camera.position, fogDensity);
            } else if (solver == SolverKind::Grid32Mode) {
                drawGridOverlay(simCfg.worldBounds, 32, scene.bodies, camera.position, fogDensity);
            } else if (solver == SolverKind::Grid64Mode) {
                drawGridOverlay(simCfg.worldBounds, 64, scene.bodies, camera.position, fogDensity);
            }
        }

        if (ship.impactTimer > 0.0f) {
            DrawSphereWires(ship.position, ship.radius + 3.0f, 6, 8, RED);
        }

        EndMode3D();

        DrawTexturePro(vignetteTex, {0.0f, 0.0f, 256.0f, 256.0f},
                       {0.0f, 0.0f, static_cast<float>(GetScreenWidth()), static_cast<float>(GetScreenHeight())},
                       {0.0f, 0.0f}, 0.0f, {255, 255, 255, 150});

        const int w = GetScreenWidth();
        const int h = GetScreenHeight();
        const bool boosting = chaseCamera && shiftHeld && IsKeyDown(KEY_W);

        // Tactical 2D Cockpit HUD
        if (chaseCamera) {
            drawAttitudeAndReticle(ship, camera, scene.bodies, collidingFlags, lockedIdx, hitMarkerTimer);
        }
        if (arcadeMode) {
            drawCoreWaypoints(ship, camera, dataCores, aliens, w, h);
        }

        drawCompassTape(ship, scene, distMode, w, chaseCamera, paused,
                        arcadeMode, wave, coresRemaining, static_cast<int>(dataCores.size()));
        drawCombatPanel(w, score, highScore, destroyedCount, activeAliens, combo, comboTimer,
                        ship.fireCooldown, ship.empCooldown, bolts.size());
        drawProximityRadar(ship, scene, dataCores, aliens, arcadeMode, distMode,
                           shipNearby, collidingFlags, lockedIdx, w, h);

        if (!compactHud) {
            drawSolverPanel(solver, distMode, simCfg.bodyCount, buildMs, queryMs, stats, pairs.size(),
                            chaseCamera, showWireframes, highlightCollisions, paused);
            drawShipTelemetryPanel(ship, simCfg.worldBounds, nearestHazardDist, boosting,
                                   arcadeMode, activeSkin, h);
            drawControlsBar(w, h);
        } else {
            drawHudFrame(16, 16, 210, 32, solverColor(solver), 185);
            hudText(TextFormat("FPS %d  |  [C] Full HUD", GetFPS()), 26, 24, 15, LIGHTGRAY);
        }

        if (bannerTimer > 0.0f && !gameOver) {
            const int bw = hudMeasure(bannerText.c_str(), 18);
            const int by = chaseCamera ? 124 : 144;
            drawHudFrame(w / 2 - bw / 2 - 18, by - 8, bw + 36, 34, bannerColor, 215);
            hudText(bannerText.c_str(), w / 2 - bw / 2, by, 18, bannerColor);
        }

        if (ship.impactTimer > 0.0f && !gameOver) {
            const float alphaFrac = std::clamp(ship.impactTimer / 0.35f, 0.0f, 1.0f);
            const unsigned char edgeAlpha = static_cast<unsigned char>(175.0f * alphaFrac);
            DrawRectangleLinesEx({0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h)},
                                 6.0f, {255, 55, 55, edgeAlpha});

            const char* impactMsg = "! HULL IMPACT !";
            const int iw = hudMeasure(impactMsg, 22);
            const int iy = chaseCamera ? 92 : 114;
            DrawRectangle(w / 2 - iw / 2 - 16, iy - 6, iw + 32, 34, {90, 14, 18, 220});
            DrawRectangleLines(w / 2 - iw / 2 - 16, iy - 6, iw + 32, 34, RED);
            hudText(impactMsg, w / 2 - iw / 2, iy, 22, RED);
        }

        if (gameOver) {
            DrawRectangle(0, 0, w, h, {4, 6, 14, 185});
            const int mw = 480;
            const int mh = 250;
            const int mx = w / 2 - mw / 2;
            const int my = h / 2 - mh / 2;
            drawHudFrame(mx, my, mw, mh, RED, 235);
            const char* title = "HULL BREACHED — GAME OVER";
            hudText(title, w / 2 - hudMeasure(title, 26) / 2, my + 24, 26, RED);
            hudText(TextFormat("Final Score: %d   (Best: %d)", score, highScore), mx + 44, my + 78, 20, GOLD);
            hudText(TextFormat("Wave Reached: %d   |   Planets Salvaged: %d", wave, coresSalvaged),
                     mx + 44, my + 114, 18, SKYBLUE);
            hudText(TextFormat("Asteroids Blasted: %d   |   Aliens Destroyed: %d",
                                destroyedCount, aliensDestroyed),
                     mx + 44, my + 144, 18, RAYWHITE);
            hudText("[R] Restart Mission     |     [G] Switch to Sandbox Mode",
                     mx + 36, my + 198, 16, Color{140, 245, 195, 255});
        }

        EndDrawing();
    }

    UnloadTexture(glowTex);
    UnloadTexture(vignetteTex);
    if (gHasHudFont) {
        UnloadFont(gHudFont);
    }
    if (skyTex.id != 0) {
        UnloadTexture(skyTex);
    }
    UnloadMaterial(skyMat);
    UnloadShader(skyShader);
    UnloadMesh(skyMesh);
    if (asteroidTex.id != 0) {
        UnloadTexture(asteroidTex);
    }
    if (hasAsteroidModel) {
        UnloadModel(asteroidModel);
    } else {
        UnloadMesh(rockMesh);
    }
    if (hasAlienModel) {
        UnloadModel(alienModel);
    }
    for (Material& pm : planetMats) {
        UnloadMaterial(pm);
    }
    UnloadMesh(planetMesh);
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
    CloseWindow();
    return 0;
}
