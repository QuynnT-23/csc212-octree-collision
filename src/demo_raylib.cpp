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
#include <utility>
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

const char* distModeName(DistributionMode mode) {
    switch (mode) {
        case DistributionMode::Uniform:
            return "Uniform Scatter";
        case DistributionMode::Clustered:
            return "Clustered Orbit";
        case DistributionMode::Mixed:
            return "Deep Space (Mixed)";
    }
    return "";
}

DistributionMode nextDistMode(DistributionMode mode) {
    switch (mode) {
        case DistributionMode::Mixed:
            return DistributionMode::Uniform;
        case DistributionMode::Uniform:
            return DistributionMode::Clustered;
        case DistributionMode::Clustered:
            return DistributionMode::Mixed;
    }
    return DistributionMode::Mixed;
}

float clusterHazardRadius(const SimulationConfig& cfg) {
    return std::max(105.0f, cfg.clusterStdDev * 4.0f);
}

bool outsideAllClusters(const Vec3& pos, const SimulationScene& scene, float minClearance) {
    const float rSq = minClearance * minClearance;
    for (const Vec3& hub : scene.clusterHubs) {
        if ((pos - hub).lengthSq() < rSq) {
            return false;
        }
    }
    return true;
}

Vec3 pushOutOfClusters(const Vec3& pos,
                       const Vec3& fallbackDir,
                       const SimulationScene& scene,
                       const AABB& worldBounds,
                       float minClearance) {
    Vec3 out = pos;
    const Vec3 minB = worldBounds.min;
    const Vec3 maxB = worldBounds.max;
    for (int pass = 0; pass < 2; ++pass) {
        bool adjusted = false;
        for (const Vec3& hub : scene.clusterHubs) {
            const Vec3 diff = out - hub;
            const float dSq = diff.lengthSq();
            if (dSq < minClearance * minClearance) {
                Vec3 dir = fallbackDir;
                if (dSq > 1e-4f) {
                    dir = diff / std::sqrt(dSq);
                } else {
                    const float fLen = dir.length();
                    dir = (fLen > 1e-4f) ? (dir / fLen) : Vec3{1.0f, 0.25f, 0.0f};
                }
                out = hub + dir * (minClearance + 8.0f);
                out.x = std::clamp(out.x, minB.x + 60.0f, maxB.x - 60.0f);
                out.y = std::clamp(out.y, minB.y + 60.0f, maxB.y - 60.0f);
                out.z = std::clamp(out.z, minB.z + 60.0f, maxB.z - 60.0f);
                adjusted = true;
            }
        }
        if (!adjusted) {
            break;
        }
    }
    return out;
}

Vec3 computeClusterAvoidance(const Vec3& pos,
                             const Vec3& goalPos,
                             float strafeSign,
                             const SimulationScene& scene,
                             float hazardRadius) {
    if (scene.clusterHubs.empty()) {
        return {0.0f, 0.0f, 0.0f};
    }

    Vec3 steer{0.0f, 0.0f, 0.0f};
    const Vec3 toGoal = goalPos - pos;
    const float goalDistSq = toGoal.lengthSq();
    const float goalDist = std::sqrt(std::max(goalDistSq, 1e-4f));
    const Vec3 goalDir = (goalDist > 1e-3f) ? (toGoal / goalDist) : Vec3{0.0f, 0.0f, 1.0f};

    const float outerR = hazardRadius + 46.0f;
    const float outerRSq = outerR * outerR;
    const float lookR = hazardRadius + 24.0f;

    for (const Vec3& hub : scene.clusterHubs) {
        const Vec3 diff = pos - hub;
        const float dSq = diff.lengthSq();
        if (dSq < outerRSq) {
            const float dist = std::sqrt(std::max(dSq, 1e-4f));
            const Vec3 radial = (dist > 1e-3f)
                                    ? (diff / dist)
                                    : Vec3{strafeSign, 0.25f, -strafeSign};
            const float span = std::max(1.0f, outerR - hazardRadius * 0.4f);
            const float urgency = std::clamp((outerR - dist) / span, 0.0f, 2.2f);
            Vec3 tangent{-radial.z * strafeSign, 0.15f * radial.y, radial.x * strafeSign};
            const float tanLen = tangent.length();
            if (tanLen > 1e-4f) {
                tangent = tangent / tanLen;
            } else {
                tangent = {0.0f, 0.0f, 1.0f};
            }
            steer += radial * (1.25f + 2.8f * urgency) + tangent * (1.45f * std::min(urgency, 1.1f));
        }

        // Proactive detour if the direct path to goalPos cuts across a cluster core.
        if (goalDist > 20.0f) {
            const Vec3 toHub = hub - pos;
            const float proj = Vec3::dot(toHub, goalDir);
            if (proj > 0.0f && proj < goalDist) {
                const Vec3 closest = pos + goalDir * proj;
                const Vec3 perp = closest - hub;
                const float perpSq = perp.lengthSq();
                if (perpSq < lookR * lookR) {
                    const float perpD = std::sqrt(std::max(perpSq, 1e-4f));
                    Vec3 side = (perpD > 1e-3f) ? (perp / perpD)
                                                : Vec3{-goalDir.z * strafeSign, 0.2f, goalDir.x * strafeSign};
                    const float weight = (lookR - perpD) / lookR;
                    steer += side * (2.2f * weight);
                }
            }
        }
    }
    return steer;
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

const char* kPlanetFS = R"(
#version 330
in vec2 fragTexCoord;
in vec3 fragNormal;
in vec3 fragWorldPos;

uniform sampler2D texture0;
uniform vec4 colDiffuse;
uniform vec3 viewPos;
uniform vec3 fogColor;
uniform float fogDensity;
uniform float uTime;
uniform vec3 rimColor;

out vec4 finalColor;

void main()
{
    vec2 driftUV = vec2(
        fragTexCoord.x + uTime * 0.008,
        fragTexCoord.y + sin(fragTexCoord.x * 6.28318 + uTime * 0.45) * 0.004
    );
    vec4 texel = texture(texture0, driftUV) * colDiffuse;
    vec3 n = normalize(fragNormal);
    vec3 v = normalize(viewPos - fragWorldPos);
    vec3 sunDir = normalize(vec3(0.55, 0.75, 0.40));
    float diff = max(dot(n, sunDir), 0.0);
    float fill = max(dot(n, -sunDir), 0.0);
    float fresnel = pow(1.0 - max(dot(n, v), 0.0), 2.4);

    vec3 lit = texel.rgb * (vec3(0.18, 0.22, 0.30) +
                            vec3(1.00, 0.96, 0.88) * diff * 0.95 +
                            vec3(0.28, 0.42, 0.68) * fill * 0.38);
    float sunWrap = clamp(dot(n, sunDir) * 0.5 + 0.55, 0.25, 1.0);
    float pulse = 0.90 + 0.10 * sin(uTime * 2.2 + fragWorldPos.y * 0.2);
    lit += rimColor * fresnel * sunWrap * pulse * 1.15;

    float d = length(viewPos - fragWorldPos);
    float fog = 1.0 - exp(-pow(d * fogDensity, 2.0));
    finalColor = vec4(mix(lit, fogColor, clamp(fog, 0.0, 1.0)), texel.a);
}
)";

const char* kRingFS = R"(
#version 330
in vec2 fragTexCoord;
in vec3 fragNormal;
in vec3 fragWorldPos;

uniform vec4 colDiffuse;
uniform vec3 viewPos;
uniform vec3 fogColor;
uniform float fogDensity;
uniform float uTime;

out vec4 finalColor;

void main()
{
    float r = clamp(fragTexCoord.y, 0.0, 1.0);
    float edgeFade = smoothstep(0.0, 0.14, r) * (1.0 - smoothstep(0.78, 1.0, r));
    float bands = 0.55 + 0.45 * sin(r * 28.0 - uTime * 0.35);
    float shimmer = 0.88 + 0.12 * sin(fragTexCoord.x * 18.849 + uTime * 1.1);
    float alpha = edgeFade * bands * shimmer * colDiffuse.a;

    float d = length(viewPos - fragWorldPos);
    float fog = 1.0 - exp(-pow(d * fogDensity, 2.0));
    vec3 col = mix(colDiffuse.rgb * (0.75 + 0.45 * bands), fogColor, clamp(fog, 0.0, 1.0));
    finalColor = vec4(col, alpha);
}
)";

const char* kBossGlowFS = R"(
#version 330
in vec2 fragTexCoord;
in vec3 fragNormal;
in vec3 fragWorldPos;

uniform vec4 colDiffuse;
uniform vec3 viewPos;
uniform vec3 fogColor;
uniform float fogDensity;
uniform float uTime;

out vec4 finalColor;

void main()
{
    float pulse = 0.84 + 0.16 * sin(uTime * 3.8 + fragWorldPos.x * 0.12 + fragWorldPos.z * 0.12);
    vec3 glowCol = colDiffuse.rgb * (1.25 * pulse);
    float d = length(viewPos - fragWorldPos);
    float fog = 1.0 - exp(-pow(d * fogDensity, 2.0));
    finalColor = vec4(mix(glowCol, fogColor, clamp(fog, 0.0, 1.0)), colDiffuse.a);
}
)";

const char* kAlienFS = R"(
#version 330
in vec2 fragTexCoord;
in vec3 fragNormal;
in vec3 fragWorldPos;

uniform sampler2D texture0;
uniform sampler2D emissiveTex;
uniform vec4 colDiffuse;
uniform vec3 viewPos;
uniform vec3 fogColor;
uniform float fogDensity;
uniform float uTime;
uniform float hasEmissive;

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
    float spec = pow(max(dot(n, h), 0.0), 56.0);
    float rim = pow(1.0 - max(dot(n, v), 0.0), 2.8);

    vec3 lit = texel.rgb * (vec3(0.24, 0.28, 0.36) +
                            vec3(1.00, 0.96, 0.88) * diff * 0.95 +
                            vec3(0.32, 0.46, 0.72) * fill * 0.48);
    lit += vec3(0.85, 0.97, 1.00) * spec * 0.55;
    lit += vec3(0.25, 0.85, 1.00) * rim * 0.45;

    if (hasEmissive > 0.5) {
        float pulse = 0.86 + 0.14 * sin(uTime * 5.0 + fragWorldPos.x * 0.25);
        vec3 em = texture(emissiveTex, fragTexCoord).rgb;
        lit += em * (1.45 * pulse);
    }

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
    if (tex.id <= 1) {
        return;
    }
    GenTextureMipmaps(&tex);
    SetTextureFilter(tex, TEXTURE_FILTER_TRILINEAR);
    SetTextureFilter(tex, TEXTURE_FILTER_ANISOTROPIC_8X);
}

// Frees only the material's own map array. UnloadMaterial() would also free its shader and
// textures, which are shared between materials here and are unloaded separately at shutdown.
void releaseMaterial(Material& material) {
    MemFree(material.maps);
    material.maps = nullptr;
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
    float turnRateSmooth = 0.0f;
    float radius = 7.5f;
    float shield = 100.0f;
    float invulnTimer = 0.0f;
    float impactTimer = 0.0f;
    float muzzleFlashTimer = 0.0f;
    float fireCooldown = 0.0f;
    float empCooldown = 0.0f;
    float missileCooldown = 0.0f;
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
    float bank = 0.0f;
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
    std::array<Vector3, 10> trail{};
    int trailCount = 0;
    float trailTimer = 0.0f;

    Vector3 forward() const {
        const float cp = std::cos(pitch);
        return {std::sin(yaw) * cp, std::sin(pitch), std::cos(yaw) * cp};
    }
};

struct ShockRing {
    Vector3 pos;
    Vector3 axis;
    float angleDeg = 0.0f;
    float radius = 2.0f;
    float maxRadius = 28.0f;
    float life = 0.35f;
    float maxLife = 0.35f;
    Color color{120, 235, 255, 255};
};

struct ShipTrailSample {
    Vector3 leftWing;
    Vector3 rightWing;
    Vector3 engine;
};

Mesh createRingMesh(float innerR, float outerR, int segments) {
    Mesh mesh{};
    const int vCount = (segments + 1) * 2;
    const int tCount = segments * 2;
    mesh.vertexCount = vCount;
    mesh.triangleCount = tCount;
    mesh.vertices = static_cast<float*>(RL_MALLOC(static_cast<std::size_t>(vCount) * 3 * sizeof(float)));
    mesh.texcoords = static_cast<float*>(RL_MALLOC(static_cast<std::size_t>(vCount) * 2 * sizeof(float)));
    mesh.normals = static_cast<float*>(RL_MALLOC(static_cast<std::size_t>(vCount) * 3 * sizeof(float)));
    mesh.indices = static_cast<unsigned short*>(RL_MALLOC(static_cast<std::size_t>(tCount) * 3 * sizeof(unsigned short)));

    for (int i = 0; i <= segments; ++i) {
        const float u = static_cast<float>(i) / static_cast<float>(segments);
        const float a = u * 6.2831853f;
        const float ca = std::cos(a);
        const float sa = std::sin(a);

        const int v0 = i * 2;
        mesh.vertices[v0 * 3 + 0] = ca * innerR;
        mesh.vertices[v0 * 3 + 1] = 0.0f;
        mesh.vertices[v0 * 3 + 2] = sa * innerR;
        mesh.normals[v0 * 3 + 0] = 0.0f;
        mesh.normals[v0 * 3 + 1] = 1.0f;
        mesh.normals[v0 * 3 + 2] = 0.0f;
        mesh.texcoords[v0 * 2 + 0] = u;
        mesh.texcoords[v0 * 2 + 1] = 0.0f;

        const int v1 = i * 2 + 1;
        mesh.vertices[v1 * 3 + 0] = ca * outerR;
        mesh.vertices[v1 * 3 + 1] = 0.0f;
        mesh.vertices[v1 * 3 + 2] = sa * outerR;
        mesh.normals[v1 * 3 + 0] = 0.0f;
        mesh.normals[v1 * 3 + 1] = 1.0f;
        mesh.normals[v1 * 3 + 2] = 0.0f;
        mesh.texcoords[v1 * 2 + 0] = u;
        mesh.texcoords[v1 * 2 + 1] = 1.0f;
    }

    for (int i = 0; i < segments; ++i) {
        const unsigned short b = static_cast<unsigned short>(i * 2);
        const std::size_t k = static_cast<std::size_t>(i) * 6;
        mesh.indices[k + 0] = b;
        mesh.indices[k + 1] = static_cast<unsigned short>(b + 1);
        mesh.indices[k + 2] = static_cast<unsigned short>(b + 2);
        mesh.indices[k + 3] = static_cast<unsigned short>(b + 1);
        mesh.indices[k + 4] = static_cast<unsigned short>(b + 3);
        mesh.indices[k + 5] = static_cast<unsigned short>(b + 2);
    }

    UploadMesh(&mesh, false);
    return mesh;
}

struct AlienBolt {
    Vec3 prevPos;
    Vec3 pos;
    Vec3 vel;
    float life = 0.0f;
    float radius = 2.0f;
};

struct AlienBoss {
    Vec3 position;
    Vec3 velocity;
    float yaw = 0.0f;
    float pitch = 0.0f;
    float bank = 0.0f;
    float radius = 36.0f;
    int hp = 55;
    int maxHp = 55;
    float fireCooldown = 2.0f;
    float volleyCooldown = 6.5f;
    float summonCooldown = 9.0f;
    float hitFlash = 0.0f;
    float orbitPhase = 0.0f;
    bool active = false;
    bool warnedWaveClear = false;
    bool phaseTwoAlerted = false;

    Vector3 forward() const {
        const float cp = std::cos(pitch);
        return {std::sin(yaw) * cp, std::sin(pitch), std::cos(yaw) * cp};
    }
};

struct EmpWave {
    Vector3 origin{};
    float timer = 0.0f;
    float duration = 0.65f;
    float maxRadius = 165.0f;
    std::vector<AABB> queriedBoxes;
};

struct ShieldHitArc {
    Vec3 dirFromShip;
    float timer = 0.0f;
    float maxTime = 0.55f;
    bool heavy = false;
};

enum class MissileTargetKind {
    Asteroid,
    Alien,
    Boss,
};

struct MissileTarget {
    MissileTargetKind kind = MissileTargetKind::Asteroid;
    std::size_t index = 0;
    Vec3 pos;
};

struct HomingMissile {
    Vec3 prevPos;
    Vec3 pos;
    Vec3 vel;
    MissileTargetKind targetKind = MissileTargetKind::Asteroid;
    std::size_t targetIdx = 0;
    float life = 3.2f;
    float launchCoast = 0.14f;
    std::array<Vector3, 12> trail{};
    int trailCount = 0;
    float trailTimer = 0.0f;
};

enum class PowerUpKind {
    Overdrive,
    EmpReset,
    ScoreSurge,
};

struct PowerUp {
    Vec3 position;
    Vec3 velocity;
    PowerUpKind kind = PowerUpKind::Overdrive;
    float life = 24.0f;
    float spin = 0.0f;
    float radius = 5.5f;
};

template <std::size_t N>
struct SoundPool {
    std::array<Sound, N> voices{};
    std::size_t next = 0;
    float baseVolume = 0.5f;
    bool valid = false;

    void load(const std::vector<int16_t>& samples, unsigned int sampleRate, float volume) {
        if (samples.empty()) {
            return;
        }
        Wave wave{};
        wave.frameCount = static_cast<unsigned int>(samples.size());
        wave.sampleRate = sampleRate;
        wave.sampleSize = 16;
        wave.channels = 1;
        wave.data = const_cast<int16_t*>(samples.data());

        voices[0] = LoadSoundFromWave(wave);
        if (!IsSoundValid(voices[0])) {
            return;
        }
        baseVolume = volume;
        SetSoundVolume(voices[0], volume);
        for (std::size_t i = 1; i < N; ++i) {
            voices[i] = LoadSoundAlias(voices[0]);
            SetSoundVolume(voices[i], volume);
        }
        valid = true;
    }

    void play(float pitch = 1.0f, float volScale = 1.0f) {
        if (!valid) {
            return;
        }
        Sound& v = voices[next];
        next = (next + 1) % N;
        SetSoundPitch(v, pitch);
        SetSoundVolume(v, std::clamp(baseVolume * volScale, 0.0f, 1.0f));
        PlaySound(v);
    }

    void unload() {
        if (!valid) {
            return;
        }
        for (std::size_t i = 1; i < N; ++i) {
            UnloadSoundAlias(voices[i]);
        }
        UnloadSound(voices[0]);
        valid = false;
    }
};

struct SoundBank {
    static constexpr unsigned int kSampleRate = 44100;
    bool ready = false;
    bool muted = false;

    SoundPool<6> blaster;
    SoundPool<4> asteroidPop;
    SoundPool<4> hitTick;
    SoundPool<3> alienDestroy;
    SoundPool<2> bossDestroy;
    SoundPool<2> empPulse;
    SoundPool<3> planetSalvage;
    SoundPool<2> waveClear;
    SoundPool<2> bossAlert;
    SoundPool<3> shieldHit;
    SoundPool<4> alienLaser;
    SoundPool<1> gameOver;
    SoundPool<2> missileLaunch;
    SoundPool<3> powerupPickup;

    template <typename Fn>
    static std::vector<int16_t> synth(float durationSec, Fn&& fn) {
        const std::size_t count = static_cast<std::size_t>(std::max(1.0f, durationSec * static_cast<float>(kSampleRate)));
        std::vector<int16_t> pcm(count, 0);
        const float dt = 1.0f / static_cast<float>(kSampleRate);
        const float attackSec = 0.004f;
        for (std::size_t i = 0; i < count; ++i) {
            const float t = static_cast<float>(i) * dt;
            const float u = static_cast<float>(i) / static_cast<float>(count);
            float env = 1.0f;
            if (t < attackSec) {
                env = t / attackSec;
            }
            if (u > 0.92f) {
                env *= (1.0f - u) / 0.08f;
            }
            const float s = std::clamp(fn(i, t, u, dt) * env, -1.0f, 1.0f);
            pcm[i] = static_cast<int16_t>(s * 30000.0f);
        }
        return pcm;
    }

    void init() {
        if (!IsAudioDeviceReady()) {
            return;
        }
        SetMasterVolume(0.75f);
        constexpr float kTwoPi = 6.2831853f;

        // 1. Twin Plasma Blaster: crisp downward FM laser chirp
        {
            float ph = 0.0f;
            float ph2 = 0.0f;
            blaster.load(synth(0.115f, [&](std::size_t, float, float u, float dt) {
                const float freq = 210.0f + 960.0f * std::exp(-u * 6.5f);
                ph += kTwoPi * freq * dt;
                ph2 += kTwoPi * (freq * 2.0f) * dt;
                const float decay = std::exp(-u * 5.2f);
                return (std::sin(ph) * 0.72f + std::sin(ph2) * 0.22f) * decay * 0.55f;
            }), kSampleRate, 0.28f);
        }

        // 2. Asteroid Shatter: low-passed crunch noise + sub thump
        {
            uint32_t rng = 0x13579BDFu;
            float lp = 0.0f;
            float ph = 0.0f;
            asteroidPop.load(synth(0.22f, [&](std::size_t, float, float u, float dt) {
                rng = rng * 1664525u + 1013904223u;
                const float white = static_cast<float>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
                lp += (white - lp) * (0.28f * (1.0f - 0.65f * u));
                const float freq = 52.0f + 115.0f * std::exp(-u * 7.0f);
                ph += kTwoPi * freq * dt;
                const float thump = std::sin(ph) * std::exp(-u * 6.5f);
                const float crackle = lp * std::exp(-u * 5.0f);
                return (crackle * 0.68f + thump * 0.52f) * 0.65f;
            }), kSampleRate, 0.36f);
        }

        // 3. Armor Hit Tick (UFO / Mothership non-lethal ping)
        {
            float ph = 0.0f;
            hitTick.load(synth(0.065f, [&](std::size_t, float, float u, float dt) {
                const float freq = 480.0f + 420.0f * (1.0f - u);
                ph += kTwoPi * freq * dt;
                return std::sin(ph) * std::exp(-u * 7.5f) * 0.48f;
            }), kSampleRate, 0.26f);
        }

        // 4. Alien Interceptor Explosion: sci-fi power-down + crunch
        {
            uint32_t rng = 0xCAFEBABEu;
            float lp = 0.0f;
            float ph = 0.0f;
            alienDestroy.load(synth(0.44f, [&](std::size_t, float, float u, float dt) {
                rng = rng * 1664525u + 1013904223u;
                const float white = static_cast<float>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
                lp += (white - lp) * 0.18f;
                const float freq = 62.0f + 390.0f * std::exp(-u * 4.5f);
                ph += kTwoPi * freq * dt;
                const float synthDrop = (std::sin(ph) + 0.35f * std::sin(ph * 1.5f)) * std::exp(-u * 3.8f);
                const float boom = lp * std::exp(-u * 3.2f);
                return (synthDrop * 0.48f + boom * 0.62f) * 0.72f;
            }), kSampleRate, 0.48f);
        }

        // 5. Mothership Boss Detonation: deep multi-stage sub-bass & rumble
        {
            uint32_t rng = 0xDEADBEEFu;
            float lp = 0.0f;
            float ph = 0.0f;
            bossDestroy.load(synth(0.95f, [&](std::size_t, float t, float u, float dt) {
                rng = rng * 1664525u + 1013904223u;
                const float white = static_cast<float>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
                lp += (white - lp) * 0.11f;
                const float freq = 28.0f + 95.0f * std::exp(-u * 3.5f);
                ph += kTwoPi * freq * dt;
                const float pulse = 0.7f + 0.3f * std::sin(t * 28.0f);
                const float sub = std::sin(ph) * std::exp(-u * 2.4f);
                const float roar = lp * pulse * std::exp(-u * 2.1f);
                return (sub * 0.60f + roar * 0.65f) * 0.80f;
            }), kSampleRate, 0.65f);
        }

        // 6. EMP Shockwave: brief rising charge + deep repulsor drop + shimmer
        {
            float ph = 0.0f;
            float shimPh = 0.0f;
            empPulse.load(synth(0.56f, [&](std::size_t, float, float u, float dt) {
                const float freq = (u < 0.12f)
                    ? (260.0f + 760.0f * (u / 0.12f))
                    : (40.0f + 340.0f * std::exp(-(u - 0.12f) * 5.5f));
                ph += kTwoPi * freq * dt;
                shimPh += kTwoPi * (680.0f - 280.0f * u) * dt;
                const float body = std::sin(ph) * std::exp(-std::max(0.0f, u - 0.10f) * 3.4f);
                const float shimmer = std::sin(shimPh) * 0.20f * std::exp(-u * 4.5f);
                return (body * 0.68f + shimmer) * 0.72f;
            }), kSampleRate, 0.55f);
        }

        // 7. Salvage Planet Chime: bright C-major ascending arpeggio
        {
            static constexpr float kNotes[4] = {523.25f, 659.25f, 783.99f, 1046.50f};
            std::array<float, 4> ph{};
            planetSalvage.load(synth(0.52f, [&](std::size_t, float t, float, float dt) {
                float mix = 0.0f;
                for (int n = 0; n < 4; ++n) {
                    const float onset = static_cast<float>(n) * 0.065f;
                    if (t >= onset) {
                        const float lt = t - onset;
                        ph[static_cast<std::size_t>(n)] += kTwoPi * kNotes[n] * dt;
                        const float env = std::min(1.0f, lt / 0.008f) * std::exp(-lt * 6.8f);
                        const float osc = std::sin(ph[static_cast<std::size_t>(n)]) * 0.75f +
                                          std::sin(ph[static_cast<std::size_t>(n)] * 2.0f) * 0.18f;
                        mix += osc * env;
                    }
                }
                return mix * 0.36f;
            }), kSampleRate, 0.44f);
        }

        // 8. Wave Clear Fanfare
        {
            static constexpr float kNotes[4] = {440.0f, 554.37f, 659.25f, 880.0f};
            std::array<float, 4> ph{};
            waveClear.load(synth(0.62f, [&](std::size_t, float t, float, float dt) {
                float mix = 0.0f;
                for (int n = 0; n < 4; ++n) {
                    const float onset = static_cast<float>(n) * 0.085f;
                    if (t >= onset) {
                        const float lt = t - onset;
                        ph[static_cast<std::size_t>(n)] += kTwoPi * kNotes[n] * dt;
                        const float env = std::min(1.0f, lt / 0.01f) * std::exp(-lt * 5.2f);
                        mix += std::sin(ph[static_cast<std::size_t>(n)]) * env;
                    }
                }
                return mix * 0.35f;
            }), kSampleRate, 0.42f);
        }

        // 9. Mothership Warning Klaxon (Wave 5+ spawn & Phase II)
        {
            float ph = 0.0f;
            bossAlert.load(synth(0.72f, [&](std::size_t, float t, float u, float dt) {
                const bool highPulse = std::fmod(t, 0.24f) < 0.12f;
                const float freq = highPulse ? 360.0f : 255.0f;
                ph += kTwoPi * freq * dt;
                const float env = (0.55f + 0.45f * std::sin(t * 26.0f)) * (1.0f - 0.35f * u);
                const float tone = std::sin(ph) * 0.7f + std::sin(ph * 2.0f) * 0.22f;
                return tone * env * 0.48f;
            }), kSampleRate, 0.45f);
        }

        // 10. Player Shield / Hull Impact
        {
            uint32_t rng = 0x55AA3311u;
            float lp = 0.0f;
            float ph = 0.0f;
            shieldHit.load(synth(0.28f, [&](std::size_t, float, float u, float dt) {
                rng = rng * 1664525u + 1013904223u;
                const float white = static_cast<float>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
                lp += (white - lp) * 0.22f;
                const float freq = 42.0f + 125.0f * std::exp(-u * 8.0f);
                ph += kTwoPi * freq * dt;
                const float thud = std::sin(ph) * std::exp(-u * 5.5f);
                const float zap = lp * std::exp(-u * 6.5f);
                return (thud * 0.65f + zap * 0.45f) * 0.72f;
            }), kSampleRate, 0.48f);
        }

        // 11. Alien Interceptor Laser Zap
        {
            float ph = 0.0f;
            alienLaser.load(synth(0.14f, [&](std::size_t, float t, float u, float dt) {
                const float freq = (320.0f + 560.0f * (1.0f - u)) + 90.0f * std::sin(t * 95.0f);
                ph += kTwoPi * freq * dt;
                return (std::sin(ph) * 0.7f + std::sin(ph * 1.5f) * 0.25f) * std::exp(-u * 5.0f) * 0.50f;
            }), kSampleRate, 0.24f);
        }

        // 12. Game Over Power-Down
        {
            float ph = 0.0f;
            gameOver.load(synth(0.75f, [&](std::size_t, float, float u, float dt) {
                const float freq = 55.0f + 260.0f * std::exp(-u * 3.2f);
                ph += kTwoPi * freq * dt;
                return (std::sin(ph) * 0.72f + std::sin(ph * 0.5f) * 0.28f) * std::exp(-u * 2.2f) * 0.58f;
            }), kSampleRate, 0.52f);
        }

        // 13. Homing Salvo Missile Launch (pneumatic pop + rocket whoosh)
        {
            uint32_t rng = 0x77119933u;
            float lp = 0.0f;
            float ph = 0.0f;
            missileLaunch.load(synth(0.32f, [&](std::size_t, float, float u, float dt) {
                rng = rng * 1664525u + 1013904223u;
                const float white = static_cast<float>(static_cast<int32_t>(rng >> 16) - 32768) / 32768.0f;
                lp += (white - lp) * (0.22f + 0.25f * (1.0f - u));
                const float freq = 140.0f + 620.0f * std::exp(-u * 8.0f);
                ph += kTwoPi * freq * dt;
                return (std::sin(ph) * 0.45f * std::exp(-u * 6.0f) + lp * 0.60f * std::exp(-u * 3.2f)) * 0.72f;
            }), kSampleRate, 0.46f);
        }

        // 14. Power-Up Pickup Chime (bright synth power chord)
        {
            static constexpr float kNotes[3] = {587.33f, 880.0f, 1174.66f};
            std::array<float, 3> ph{};
            powerupPickup.load(synth(0.36f, [&](std::size_t, float t, float, float dt) {
                float mix = 0.0f;
                for (int n = 0; n < 3; ++n) {
                    const float onset = static_cast<float>(n) * 0.045f;
                    if (t >= onset) {
                        const float lt = t - onset;
                        ph[static_cast<std::size_t>(n)] += kTwoPi * kNotes[n] * dt;
                        const float env = std::min(1.0f, lt / 0.006f) * std::exp(-lt * 7.5f);
                        mix += (std::sin(ph[static_cast<std::size_t>(n)]) * 0.7f +
                                std::sin(ph[static_cast<std::size_t>(n)] * 2.0f) * 0.2f) * env;
                    }
                }
                return mix * 0.38f;
            }), kSampleRate, 0.45f);
        }

        ready = true;
    }

    void setMuted(bool m) {
        muted = m;
        if (ready) {
            SetMasterVolume(muted ? 0.0f : 0.75f);
        }
    }

    void playBlaster(std::mt19937& rng) {
        if (!ready || muted) return;
        std::uniform_real_distribution<float> pitchDist(0.95f, 1.06f);
        blaster.play(pitchDist(rng), 1.0f);
    }

    void playAsteroidPop(std::mt19937& rng) {
        if (!ready || muted) return;
        std::uniform_real_distribution<float> pitchDist(0.86f, 1.15f);
        asteroidPop.play(pitchDist(rng), 1.0f);
    }

    void playHitTick(std::mt19937& rng) {
        if (!ready || muted) return;
        std::uniform_real_distribution<float> pitchDist(0.94f, 1.08f);
        hitTick.play(pitchDist(rng), 1.0f);
    }

    void playAlienDestroy(std::mt19937& rng) {
        if (!ready || muted) return;
        std::uniform_real_distribution<float> pitchDist(0.92f, 1.08f);
        alienDestroy.play(pitchDist(rng), 1.0f);
    }

    void playBossDestroy() {
        if (!ready || muted) return;
        bossDestroy.play(1.0f, 1.0f);
    }

    void playEmpPulse() {
        if (!ready || muted) return;
        empPulse.play(1.0f, 1.0f);
    }

    void playPlanetSalvage() {
        if (!ready || muted) return;
        planetSalvage.play(1.0f, 1.0f);
    }

    void playWaveClear() {
        if (!ready || muted) return;
        waveClear.play(1.0f, 1.0f);
    }

    void playBossAlert() {
        if (!ready || muted) return;
        bossAlert.play(1.0f, 1.0f);
    }

    void playShieldHit() {
        if (!ready || muted) return;
        shieldHit.play(1.0f, 1.0f);
    }

    void playAlienLaser(float distToPlayer) {
        if (!ready || muted) return;
        const float atten = std::clamp(1.0f - distToPlayer / 750.0f, 0.15f, 1.0f);
        alienLaser.play(1.0f, atten);
    }

    void playGameOver() {
        if (!ready || muted) return;
        gameOver.play(1.0f, 1.0f);
    }

    void playMissileLaunch() {
        if (!ready || muted) return;
        missileLaunch.play(1.0f, 1.0f);
    }

    void playPowerupPickup() {
        if (!ready || muted) return;
        powerupPickup.play(1.0f, 1.0f);
    }

    void shutdown() {
        if (!ready) {
            return;
        }
        blaster.unload();
        asteroidPop.unload();
        hitTick.unload();
        alienDestroy.unload();
        bossDestroy.unload();
        empPulse.unload();
        planetSalvage.unload();
        waveClear.unload();
        bossAlert.unload();
        shieldHit.unload();
        alienLaser.unload();
        gameOver.unload();
        missileLaunch.unload();
        powerupPickup.unload();
        ready = false;
    }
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

Color powerUpColor(PowerUpKind kind) {
    switch (kind) {
        case PowerUpKind::Overdrive:
            return {80, 240, 255, 255};
        case PowerUpKind::EmpReset:
            return {85, 255, 185, 255};
        case PowerUpKind::ScoreSurge:
            return {255, 210, 65, 255};
    }
    return WHITE;
}

const char* powerUpLabel(PowerUpKind kind) {
    switch (kind) {
        case PowerUpKind::Overdrive:
            return "OVERDRIVE";
        case PowerUpKind::EmpReset:
            return "EMP +SHIELD";
        case PowerUpKind::ScoreSurge:
            return "2X SCORE";
    }
    return "";
}

void spawnPowerUp(std::vector<PowerUp>& powerUps,
                  const Vec3& origin,
                  std::mt19937& rng,
                  bool fromAlien) {
    if (powerUps.size() >= 18) {
        return;
    }
    std::uniform_real_distribution<float> chance(0.0f, 1.0f);
    if (chance(rng) > (fromAlien ? 0.55f : 0.045f)) {
        return;
    }
    std::uniform_int_distribution<int> kindDist(0, 2);
    std::uniform_real_distribution<float> velDist(-10.0f, 10.0f);
    const PowerUpKind kind = static_cast<PowerUpKind>(kindDist(rng));
    powerUps.push_back({
        origin,
        {velDist(rng), velDist(rng), velDist(rng)},
        kind,
        24.0f,
        0.0f,
        5.5f,
    });
}

void respawnAsteroid(Body& b,
                     std::size_t idx,
                     const SimulationScene& scene,
                     const SimulationConfig& cfg,
                     DistributionMode mode,
                     std::mt19937& rng) {
    const Vec3 minB = cfg.worldBounds.min;
    const Vec3 maxB = cfg.worldBounds.max;

    if (mode == DistributionMode::Uniform || scene.clusterHubs.empty() || idx >= scene.clusteredBodyCount) {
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
                    SimulationScene& scene,
                    const SimulationConfig& cfg,
                    DistributionMode mode,
                    int count,
                    std::mt19937& rng) {
    (void)mode;
    cores.clear();
    const Vec3 minB = cfg.worldBounds.min;
    const Vec3 maxB = cfg.worldBounds.max;
    std::uniform_real_distribution<float> dx(minB.x + 120.0f, maxB.x - 120.0f);
    std::uniform_real_distribution<float> dy(minB.y + 120.0f, maxB.y - 120.0f);
    std::uniform_real_distribution<float> dz(minB.z + 120.0f, maxB.z - 120.0f);
    std::uniform_real_distribution<float> angleDist(0.0f, 6.283185f);
    std::uniform_real_distribution<float> elevDist(-0.55f, 0.55f);

    for (int i = 0; i < count; ++i) {
        const int pType = i % 3;
        const bool ringed = (pType == 1 || (pType == 2 && (i % 2 == 1)));
        const float pRadius = (pType == 1) ? 13.5f : 11.5f;
        const float minHubDist = clusterHazardRadius(cfg) + pRadius + 42.0f;
        constexpr float kMinPlanetSpacing = 120.0f;
        std::uniform_real_distribution<float> hubOrbitDist(minHubDist + 24.0f, minHubDist + 220.0f);

        Vec3 pos{0.0f, 0.0f, 0.0f};
        bool placed = false;
        for (int attempt = 0; attempt < 80; ++attempt) {
            Vec3 cand;
            if (!scene.clusterHubs.empty() && (i % 2 == 0) && attempt < 40) {
                // Place half the planets in scenic perimeter orbits outside dense asteroid clusters.
                const Vec3& hub = scene.clusterHubs[static_cast<std::size_t>(i) % scene.clusterHubs.size()];
                const float theta = angleDist(rng);
                const float elev = elevDist(rng);
                const float r = hubOrbitDist(rng);
                const float cosE = std::cos(elev);
                cand = {
                    std::clamp(hub.x + std::cos(theta) * cosE * r, minB.x + 110.0f, maxB.x - 110.0f),
                    std::clamp(hub.y + std::sin(elev) * r, minB.y + 110.0f, maxB.y - 110.0f),
                    std::clamp(hub.z + std::sin(theta) * cosE * r, minB.z + 110.0f, maxB.z - 110.0f),
                };
            } else {
                cand = {dx(rng), dy(rng), dz(rng)};
            }

            if (!outsideAllClusters(cand, scene, minHubDist)) {
                continue;
            }
            bool nearPlanet = false;
            for (const DataCore& existing : cores) {
                if ((cand - existing.position).lengthSq() < kMinPlanetSpacing * kMinPlanetSpacing) {
                    nearPlanet = true;
                    break;
                }
            }
            if (!nearPlanet) {
                pos = cand;
                placed = true;
                break;
            }
        }
        if (!placed) {
            pos = pushOutOfClusters({dx(rng), dy(rng), dz(rng)},
                                    {1.0f, 0.35f, -0.7f},
                                    scene,
                                    cfg.worldBounds,
                                    minHubDist + 10.0f);
        }

        // Clear any stray scattered asteroids that spawned overlapping this planet surface.
        for (Body& b : scene.bodies) {
            const Vec3 diff = b.position - pos;
            const float clearR = pRadius + b.radius + 16.0f;
            const float dSq = diff.lengthSq();
            if (dSq < clearR * clearR) {
                const Vec3 outDir = (dSq > 1e-4f) ? (diff / std::sqrt(dSq)) : Vec3{0.0f, 1.0f, 0.0f};
                b.position = pos + outDir * (clearR + 8.0f);
            }
        }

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
        const Vec3 rawPos{
            std::clamp(center.x + std::cos(sectorAngle) * spawnR, minB.x + 70.0f, maxB.x - 70.0f),
            std::clamp(center.y + yOff(rng), minB.y + 70.0f, maxB.y - 70.0f),
            std::clamp(center.z + std::sin(sectorAngle) * spawnR, minB.z + 70.0f, maxB.z - 70.0f),
        };
        const Vec3 pos = pushOutOfClusters(
            rawPos,
            {std::cos(sectorAngle), 0.25f, std::sin(sectorAngle)},
            scene,
            cfg.worldBounds,
            clusterHazardRadius(cfg) + 28.0f);
        const float sign = (i % 2 == 0) ? 1.0f : -1.0f;
        AlienShip alien;
        alien.position = pos;
        alien.velocity = {0.0f, 0.0f, 0.0f};
        alien.radius = 7.5f;
        alien.hp = hp;
        alien.maxHp = hp;
        alien.fireCooldown = cdDist(rng);
        alien.strafeSign = sign;
        alien.orbitPhase = sectorAngle;
        alien.preferredDist = prefDistRange(rng);
        alien.speedMult = speedRange(rng);
        alien.alive = true;
        aliens.push_back(alien);
    }
}

// Additive glow pass. Glow sprites must not write depth: their transparent corners would
// otherwise punch dark squares into any glow drawn behind them later in the frame.
void beginGlow() {
    BeginBlendMode(BLEND_ADDITIVE);  // also flushes pending opaque geometry
    rlDisableDepthMask();
}

void endGlow() {
    EndBlendMode();
    rlEnableDepthMask();
}

void drawAlienShipModel(const AlienShip& alien,
                        Model* alienModel,
                        bool hasAlienModel,
                        bool isAlienUfoGlb,
                        const Camera3D& camera,
                        const Texture2D& glowTex,
                        float animTime) {
    const Vector3 fwd = Vector3Normalize(alien.forward());
    const Vector3 baseLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
    const Vector3 baseUp = Vector3CrossProduct(fwd, baseLeft);
    const float cb = std::cos(alien.bank);
    const float sb = std::sin(alien.bank);
    const Vector3 left = Vector3Add(Vector3Scale(baseLeft, cb), Vector3Scale(baseUp, sb));
    const Vector3 up = Vector3CrossProduct(fwd, left);
    const Vector3 pos = toRayVec(alien.position);

    const float pulse = 0.86f + 0.14f * std::sin(animTime * 8.0f + alien.orbitPhase);

    if (alien.trailCount > 1) {
        beginGlow();
        for (int t = 1; t < alien.trailCount; ++t) {
            const float frac = static_cast<float>(t) / static_cast<float>(alien.trailCount - 1);
            const unsigned char a = static_cast<unsigned char>(135.0f * frac * frac);
            DrawCylinderEx(alien.trail[static_cast<std::size_t>(t - 1)],
                           alien.trail[static_cast<std::size_t>(t)],
                           0.25f + 0.85f * frac, 0.35f + 0.95f * frac, 5, {255, 65, 160, a});
        }
        endGlow();
    }

    if (hasAlienModel && alienModel != nullptr) {
        if (isAlienUfoGlb) {
            constexpr float kUfoScale = 18.0f;  // ~17.5u diameter saucer matching 7.5u collision radius
            Matrix orient = MatrixIdentity();
            orient.m0 = left.x * kUfoScale;
            orient.m1 = left.y * kUfoScale;
            orient.m2 = left.z * kUfoScale;
            orient.m4 = up.x * kUfoScale;
            orient.m5 = up.y * kUfoScale;
            orient.m6 = up.z * kUfoScale;
            orient.m8 = fwd.x * kUfoScale;
            orient.m9 = fwd.y * kUfoScale;
            orient.m10 = fwd.z * kUfoScale;
            const Matrix spinCenter = MatrixMultiply(MatrixTranslate(0.0f, -0.192f, 0.0f),
                                                     MatrixRotateY(animTime * 1.75f + alien.orbitPhase));
            alienModel->transform = MatrixMultiply(spinCenter, orient);
            const Color tint = (alien.hitFlash > 0.0f) ? Color{255, 160, 180, 255} : WHITE;
            DrawModel(*alienModel, pos, 1.0f, tint);
            beginGlow();
            DrawBillboard(camera, glowTex, Vector3Subtract(pos, Vector3Scale(up, 1.8f)),
                          12.0f * pulse, {80, 240, 255, 180});
            DrawBillboard(camera, glowTex, Vector3Add(pos, Vector3Scale(fwd, -7.0f)),
                          8.5f * pulse, {255, 65, 150, 185});
            endGlow();
            return;
        }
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
        beginGlow();
        DrawBillboard(camera, glowTex, Vector3Add(pos, Vector3Scale(fwd, -5.5f)),
                      9.0f * pulse, {255, 65, 150, 210});
        endGlow();
        return;
    }

    // Procedural alien saucer-interceptor fallback until custom alien model/skin is registered
    const Color hullCol = (alien.hitFlash > 0.0f) ? WHITE : Color{95, 32, 130, 255};
    const Color wingCol = (alien.hitFlash > 0.0f) ? ORANGE : Color{210, 45, 95, 255};
    const Color domeCol = {85, 255, 135, 255};

    DrawCylinderEx(Vector3Subtract(pos, Vector3Scale(up, 1.5f)),
                   Vector3Add(pos, Vector3Scale(up, 1.5f)), 7.2f, 5.4f, 10, hullCol);
    DrawSphere(Vector3Add(pos, Vector3Scale(up, 2.2f)), 2.8f * pulse, domeCol);

    const Vector3 nose = Vector3Add(pos, Vector3Scale(fwd, 9.5f));
    const Vector3 tail = Vector3Add(pos, Vector3Scale(fwd, -6.5f));
    const Vector3 lTip = Vector3Add(tail, Vector3Scale(left, 9.0f));
    const Vector3 rTip = Vector3Add(tail, Vector3Scale(left, -9.0f));
    DrawTriangle3D(nose, lTip, rTip, wingCol);
    DrawTriangle3D(nose, rTip, lTip, wingCol);

    beginGlow();
    DrawBillboard(camera, glowTex, Vector3Add(pos, Vector3Scale(fwd, -6.0f)),
                  10.5f * pulse, {255, 65, 150, 215});
    endGlow();
}

void spawnAlienBoss(AlienBoss& boss,
                    const SimulationScene& scene,
                    const SimulationConfig& cfg,
                    int wave,
                    const PlayerShip& ship,
                    std::mt19937& rng) {
    if (wave < 5) {
        boss.active = false;
        return;
    }

    const Vec3 minB = cfg.worldBounds.min;
    const Vec3 maxB = cfg.worldBounds.max;
    std::uniform_real_distribution<float> angleDist(0.0f, 6.283185f);
    std::uniform_real_distribution<float> yDist(-95.0f, 95.0f);

    const float angle = angleDist(rng);
    const float spawnDist = 420.0f;
    const float pad = boss.radius + 45.0f;
    const Vec3 rawPos{
        std::clamp(ship.position.x + std::cos(angle) * spawnDist, minB.x + pad, maxB.x - pad),
        std::clamp(ship.position.y + yDist(rng), minB.y + pad, maxB.y - pad),
        std::clamp(ship.position.z + std::sin(angle) * spawnDist, minB.z + pad, maxB.z - pad),
    };
    boss.position = pushOutOfClusters(
        rawPos,
        {std::cos(angle), 0.2f, std::sin(angle)},
        scene,
        cfg.worldBounds,
        clusterHazardRadius(cfg) + boss.radius + 35.0f);
    boss.velocity = {0.0f, 0.0f, 0.0f};
    boss.yaw = std::atan2(ship.position.x - boss.position.x, ship.position.z - boss.position.z);
    boss.pitch = 0.0f;
    boss.bank = 0.0f;
    boss.maxHp = 55 + (wave - 5) * 20;
    boss.hp = boss.maxHp;
    boss.fireCooldown = 2.2f;
    boss.volleyCooldown = 6.5f;
    boss.summonCooldown = 9.5f;
    boss.hitFlash = 0.0f;
    boss.orbitPhase = angle;
    boss.active = true;
    boss.warnedWaveClear = false;
    boss.phaseTwoAlerted = false;
}

void drawAlienBossModel(const AlienBoss& boss,
                        Model* bossModel,
                        bool hasBossModel,
                        const Camera3D& camera,
                        const Texture2D& glowTex,
                        float animTime) {
    if (!boss.active) {
        return;
    }
    const Vector3 fwd = Vector3Normalize(boss.forward());
    const Vector3 baseLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
    const Vector3 baseUp = Vector3CrossProduct(fwd, baseLeft);
    const float cb = std::cos(boss.bank);
    const float sb = std::sin(boss.bank);
    const Vector3 left = Vector3Add(Vector3Scale(baseLeft, cb), Vector3Scale(baseUp, sb));
    const Vector3 up = Vector3CrossProduct(fwd, left);
    const Vector3 pos = toRayVec(boss.position);
    const float pulse = 0.88f + 0.12f * std::sin(animTime * 4.5f);

    if (hasBossModel && bossModel != nullptr) {
        constexpr float kBossScale = 28.0f;  // ~78u wingspan capital dreadnought matching 36u hit radius
        Matrix orient = MatrixIdentity();
        orient.m0 = left.x * kBossScale;
        orient.m1 = left.y * kBossScale;
        orient.m2 = left.z * kBossScale;
        orient.m4 = up.x * kBossScale;
        orient.m5 = up.y * kBossScale;
        orient.m6 = up.z * kBossScale;
        orient.m8 = fwd.x * kBossScale;
        orient.m9 = fwd.y * kBossScale;
        orient.m10 = fwd.z * kBossScale;
        // Center model bounds vertically/longitudinally around boss.position
        bossModel->transform = MatrixMultiply(MatrixTranslate(0.0f, -0.931f, -0.024f), orient);

        const Color tint = (boss.hitFlash > 0.0f) ? Color{255, 190, 190, 255} : WHITE;
        DrawModel(*bossModel, pos, 1.0f, tint);
    } else {
        const Color hull = (boss.hitFlash > 0.0f) ? WHITE : Color{70, 24, 96, 255};
        DrawSphereEx(pos, boss.radius * 0.75f, 10, 8, hull);
        DrawCylinderEx(Vector3Subtract(pos, Vector3Scale(left, 34.0f)),
                       Vector3Add(pos, Vector3Scale(left, 34.0f)), 7.0f, 7.0f, 8, Color{150, 35, 70, 255});
    }

    if (boss.hitFlash > 0.0f) {
        DrawSphereWires(pos, boss.radius + 2.5f, 8, 12, {255, 120, 160, 140});
    }

    // Twin capital reactor thrusters + ventral energy core glow
    beginGlow();
    for (int side : {-1, 1}) {
        const Vector3 thruster = Vector3Add(
            Vector3Add(pos, Vector3Scale(fwd, -30.0f)),
            Vector3Scale(left, static_cast<float>(side) * 14.0f));
        DrawBillboard(camera, glowTex, thruster, 28.0f * pulse, {255, 70, 105, 220});
    }
    DrawBillboard(camera, glowTex, pos, 54.0f * pulse, {255, 40, 85, 85});
    endGlow();
}

// ---------------------------------------------------------------------------
// Game phases & hyperspace fleet-arrival cutscene
// ---------------------------------------------------------------------------
struct GamePhase {
    int firstWave;
    const char* numeral;
    const char* title;
    const char* subtitle;
    int fleetSize;  // UFOs shown in the cutscene (0 = no cutscene for this phase)
};

constexpr std::array<GamePhase, 4> kPhases = {{
    {1, "I", "SALVAGE RUN", "Recover every planet in the sector", 0},
    {3, "II", "FIRST CONTACT", "Alien interceptors have entered the sector", 9},
    {5, "III", "INVASION FLEET", "Destroy the mothership", 13},
    {7, "IV", "LAST STAND", "The main fleet is here. Hold the sector", 17},
}};

std::size_t phaseIndexForWave(int wave) {
    std::size_t idx = 0;
    for (std::size_t i = 0; i < kPhases.size(); ++i) {
        if (wave >= kPhases[i].firstWave) {
            idx = i;
        }
    }
    return idx;
}

float smooth01(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// One ship in the arriving formation. The first `realCount` entries are the squadron the
// player fights afterwards; the rest are escorts that jump back out before play resumes.
struct FleetShip {
    AlienShip ship;
    Vector3 slot{};
    float arriveAt = 0.0f;
    float departAt = -1.0f;  // < 0 stays in the sector
    float streak = 0.0f;     // current light-streak length behind the ship
    bool visible = false;
    bool arrived = false;
};

struct FleetCutscene {
    static constexpr float kJumpTime = 0.45f;      // seconds spent streaking in
    static constexpr float kJumpDistance = 1600.0f;
    static constexpr float kCutToFleet = 2.2f;     // player shot -> fleet shot
    static constexpr float kPulseAt = 1.1f;        // gravity wave clears the jump zone
    static constexpr float kPulseRadius = 230.0f;
    static constexpr float kBlendOut = 1.5f;       // camera glide back to gameplay

    bool active = false;
    bool pulseDone = false;
    bool hasBoss = false;
    float t = 0.0f;
    float bossAt = 0.0f;
    float bossStreak = 0.0f;
    bool bossVisible = false;
    bool bossArrived = false;
    float titleAt = 0.0f;
    float endAt = 0.0f;
    std::size_t phase = 0;
    std::size_t realCount = 0;
    Vector3 anchor{};
    Vector3 fwd{0.0f, 0.0f, -1.0f};  // direction the fleet faces (toward the player)
    Vector3 left{1.0f, 0.0f, 0.0f};
    std::vector<FleetShip> fleet;
    std::vector<std::pair<uint32_t, Vec3>> pushedRocks;  // body index + velocity before the pulse
};

// Distance still to travel along the jump axis at time `t` for a ship arriving at `arriveAt`:
// a hard deceleration out of hyperspace followed by a short forward drift into its slot.
float jumpOffset(float t, float arriveAt) {
    const float s = std::clamp((t - (arriveAt - FleetCutscene::kJumpTime)) / FleetCutscene::kJumpTime, 0.0f, 1.0f);
    const float settled = std::max(0.0f, t - arriveAt);
    return FleetCutscene::kJumpDistance * (1.0f - s) * (1.0f - s) + 16.0f * std::exp(-2.5f * settled);
}

float jumpStreak(float t, float arriveAt) {
    return 520.0f * std::exp(-6.0f * std::max(0.0f, t - arriveAt));
}

void startFleetCutscene(FleetCutscene& cs,
                        std::size_t phase,
                        const PlayerShip& ship,
                        const SimulationScene& scene,
                        const SimulationConfig& cfg,
                        const std::vector<AlienShip>& aliens,
                        const AlienBoss& boss) {
    cs = FleetCutscene{};
    cs.active = true;
    cs.phase = phase;
    cs.hasBoss = boss.active;
    cs.realCount = aliens.size();

    // Arrive ahead of the player, or toward the sector centre if they are near a wall,
    // so the whole formation always fits inside the world bounds.
    Vector3 dir{std::sin(ship.yaw), 0.0f, std::cos(ship.yaw)};
    const Vector3 toCenter{-ship.position.x, 0.0f, -ship.position.z};
    if (Vector3Length(toCenter) > 300.0f) {
        dir = Vector3Normalize(toCenter);
    }
    const float span = cs.hasBoss ? 420.0f : 360.0f;
    constexpr float kPad = 260.0f;
    cs.anchor = {
        std::clamp(ship.position.x + dir.x * span, cfg.worldBounds.min.x + kPad, cfg.worldBounds.max.x - kPad),
        std::clamp(ship.position.y + 20.0f, cfg.worldBounds.min.y + kPad, cfg.worldBounds.max.y - kPad),
        std::clamp(ship.position.z + dir.z * span, cfg.worldBounds.min.z + kPad, cfg.worldBounds.max.z - kPad),
    };
    cs.anchor = toRayVec(pushOutOfClusters(
        toVec3(cs.anchor),
        toVec3(dir),
        scene,
        cfg.worldBounds,
        clusterHazardRadius(cfg) + (cs.hasBoss ? 75.0f : 45.0f)));
    cs.fwd = Vector3Normalize({ship.position.x - cs.anchor.x, 0.0f, ship.position.z - cs.anchor.z});
    cs.left = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, cs.fwd));

    const std::size_t total = std::max<std::size_t>(cs.realCount, static_cast<std::size_t>(kPhases[phase].fleetSize));
    constexpr float kFirstArrival = 2.75f;
    constexpr float kStagger = 0.13f;
    constexpr std::size_t kPerLayer = 9;
    for (std::size_t i = 0; i < total; ++i) {
        FleetShip fs;
        if (i < cs.realCount) {
            fs.ship = aliens[i];
        } else {
            fs.ship.orbitPhase = static_cast<float>(i) * 1.3f;
        }
        // Chevron wings; a second chevron is stacked above the first for large fleets. With a
        // mothership the wings start outside its hull, and nobody takes the centre slot.
        const std::size_t layer = i / kPerLayer;
        const std::size_t k = i % kPerLayer + (cs.hasBoss ? 1 : 0);
        const float rank = static_cast<float>((k + 1) / 2);
        const float side = (k % 2 == 0) ? 1.0f : -1.0f;
        const float lateral = (rank > 0.0f) ? (cs.hasBoss ? 34.0f : 0.0f) + rank * 25.0f : 0.0f;
        fs.slot = Vector3Add(cs.anchor, Vector3Scale(cs.left, side * lateral));
        fs.slot = Vector3Add(fs.slot, Vector3Scale(cs.fwd, -rank * 20.0f - static_cast<float>(layer) * 30.0f));
        fs.slot.y += static_cast<float>(layer) * 38.0f + rank * 3.0f;
        fs.ship.yaw = std::atan2(cs.fwd.x, cs.fwd.z);
        fs.ship.pitch = 0.0f;
        fs.ship.bank = 0.0f;
        fs.ship.trailCount = 0;
        fs.arriveAt = kFirstArrival + static_cast<float>(i) * kStagger;
        cs.fleet.push_back(fs);
    }

    const float lastArrival = kFirstArrival + static_cast<float>(total - 1) * kStagger;
    cs.bossAt = lastArrival + 0.75f;
    cs.titleAt = (cs.hasBoss ? cs.bossAt : lastArrival) + 0.45f;
    cs.endAt = cs.titleAt + 3.4f;
    for (std::size_t i = cs.realCount; i < cs.fleet.size(); ++i) {
        cs.fleet[i].departAt = cs.endAt - 1.7f + static_cast<float>(i - cs.realCount) * 0.05f;
    }
}

// Places every ship for the current time and emits arrival flashes.
void updateFleetCutscene(FleetCutscene& cs,
                         AlienBoss& boss,
                         std::vector<ShockRing>& rings,
                         float& cameraShake) {
    const float yawDeg = std::atan2(cs.fwd.x, cs.fwd.z) * RAD2DEG;
    const Vector3 exitDir = Vector3Normalize({cs.fwd.x, 0.28f, cs.fwd.z});
    for (FleetShip& fs : cs.fleet) {
        fs.visible = cs.t >= fs.arriveAt - FleetCutscene::kJumpTime;
        fs.streak = jumpStreak(cs.t, fs.arriveAt);
        Vector3 pos = Vector3Add(fs.slot, Vector3Scale(cs.fwd, -jumpOffset(cs.t, fs.arriveAt)));
        if (!fs.arrived && cs.t >= fs.arriveAt) {
            fs.arrived = true;
            cameraShake = std::max(cameraShake, 0.22f);
            rings.push_back({fs.slot, {0.0f, 1.0f, 0.0f}, yawDeg, 3.0f, 30.0f, 0.45f, 0.45f, {120, 215, 255, 255}});
        }
        if (fs.departAt >= 0.0f && cs.t > fs.departAt) {
            const float q = (cs.t - fs.departAt) / 0.7f;
            pos = Vector3Add(pos, Vector3Scale(exitDir, 1500.0f * q * q * q));
            fs.ship.pitch = 0.27f * smooth01(q * 3.0f);
            fs.streak = 420.0f * std::clamp(q * q, 0.0f, 1.0f);
            fs.visible = q < 1.0f;
        }
        fs.ship.position = toVec3(pos);
    }

    if (cs.hasBoss) {
        cs.bossVisible = cs.t >= cs.bossAt - FleetCutscene::kJumpTime;
        cs.bossStreak = jumpStreak(cs.t, cs.bossAt);
        boss.position = toVec3(Vector3Add(cs.anchor, Vector3Scale(cs.fwd, -jumpOffset(cs.t, cs.bossAt))));
        boss.velocity = {0.0f, 0.0f, 0.0f};
        boss.yaw = std::atan2(cs.fwd.x, cs.fwd.z);
        boss.pitch = 0.0f;
        boss.bank = 0.0f;
        if (!cs.bossArrived && cs.t >= cs.bossAt) {
            cs.bossArrived = true;
            cameraShake = std::max(cameraShake, 1.1f);
            rings.push_back({cs.anchor, {0.0f, 1.0f, 0.0f}, yawDeg, 10.0f, 170.0f, 0.8f, 0.8f, {255, 120, 150, 255}});
            rings.push_back({cs.anchor, {1.0f, 0.0f, 0.0f}, 90.0f, 10.0f, 130.0f, 0.65f, 0.65f, {150, 215, 255, 255}});
        }
    }
}

// Hands the formation over to normal gameplay: the squadron starts exactly where it was shown.
void finishFleetCutscene(FleetCutscene& cs, std::vector<AlienShip>& aliens, AlienBoss& boss, PlayerShip& ship) {
    for (std::size_t i = 0; i < cs.realCount && i < aliens.size(); ++i) {
        AlienShip& alien = aliens[i];
        alien.position = toVec3(cs.fleet[i].slot);
        alien.velocity = toVec3(Vector3Scale(cs.fwd, 30.0f));
        alien.yaw = cs.fleet[i].ship.yaw;
        alien.pitch = 0.0f;
        alien.bank = 0.0f;
        alien.trailCount = 0;
        alien.fireCooldown = std::max(alien.fireCooldown, 1.6f);
    }
    if (cs.hasBoss) {
        boss.position = toVec3(cs.anchor);
        // Continue the boss's orbit from its arrival point instead of cutting across the player.
        boss.orbitPhase = std::atan2(cs.anchor.z - ship.position.z, cs.anchor.x - ship.position.x);
        boss.fireCooldown = std::max(boss.fireCooldown, 2.2f);
    }
    ship.velocity = {0.0f, 0.0f, 0.0f};
    ship.invulnTimer = std::max(ship.invulnTimer, 1.5f);
    cs.active = false;
}

// Cinematic camera: over the player's shoulder, then a low orbit around the arriving fleet,
// then one continuous pull-back that lands on the gameplay camera.
void applyCutsceneCamera(const FleetCutscene& cs, const PlayerShip& ship, Camera3D& camera) {
    const Camera3D gameplay = camera;
    if (cs.t < FleetCutscene::kCutToFleet) {
        const float push = smooth01(cs.t / FleetCutscene::kCutToFleet);
        // Behind the ship along the true line to the fleet, which can arrive well above or below it.
        const Vector3 behind = Vector3Normalize(Vector3Subtract(ship.position, cs.anchor));
        camera.position = Vector3Add(ship.position, Vector3Scale(behind, 40.0f - 9.0f * push));
        camera.position = Vector3Add(camera.position, Vector3Scale(cs.left, 15.0f - 3.0f * push));
        camera.position.y += 8.0f;
        camera.target = cs.anchor;
        return;
    }
    const float orbit = smooth01((cs.t - FleetCutscene::kCutToFleet) / (cs.endAt - FleetCutscene::kCutToFleet));
    const float angle = (62.0f - 50.0f * orbit) * DEG2RAD;
    const float dist = (cs.hasBoss ? 185.0f : 130.0f) - 20.0f * orbit;
    camera.position = Vector3Add(cs.anchor, Vector3Scale(cs.fwd, std::cos(angle) * dist));
    camera.position = Vector3Add(camera.position, Vector3Scale(cs.left, std::sin(angle) * dist));
    camera.position.y += -16.0f + 44.0f * orbit;
    camera.target = Vector3Add(cs.anchor, Vector3Scale(cs.fwd, -28.0f));
    camera.target.y += cs.hasBoss ? 4.0f : -4.0f;

    const float blend = smooth01((cs.t - (cs.endAt - FleetCutscene::kBlendOut)) / FleetCutscene::kBlendOut);
    if (blend > 0.0f) {
        camera.position = Vector3Lerp(camera.position, gameplay.position, blend);
        camera.position.y += 26.0f * std::sin(blend * PI);  // arc over the player's ship
        camera.target = Vector3Lerp(camera.target, gameplay.target, blend);
    }
}

void drawJumpStreak(const Camera3D& camera,
                    const Texture2D& glowTex,
                    const Vector3& pos,
                    const Vector3& back,
                    float length,
                    float width,
                    Color outer) {
    if (length < 3.0f) {
        return;
    }
    const float heat = std::clamp(length / 300.0f, 0.0f, 1.0f);
    const Vector3 tail = Vector3Add(pos, Vector3Scale(back, length));
    // Nested translucent cones fake a soft radial falloff from a thin white core.
    constexpr int kLayers = 6;
    outer.a = static_cast<unsigned char>(34.0f * heat);
    for (int i = 0; i < kLayers; ++i) {
        const float f = 1.0f - static_cast<float>(i) / static_cast<float>(kLayers);
        const Vector3 end = Vector3Lerp(tail, pos, 0.45f * f);
        DrawCylinderEx(pos, end, width * f, 0.02f, 14, outer);
    }
    DrawCylinderEx(pos, tail, width * 0.10f, 0.02f, 8, {225, 245, 255, static_cast<unsigned char>(190.0f * heat)});
    DrawBillboard(camera, glowTex, pos, width * 9.0f * heat + 4.0f,
                  {190, 228, 255, static_cast<unsigned char>(200.0f * heat)});
}

void drawCutsceneFleet(const FleetCutscene& cs,
                       const AlienBoss& boss,
                       Model* alienModel,
                       bool hasAlienModel,
                       bool isAlienUfoGlb,
                       Model* bossModel,
                       bool hasBossModel,
                       const Camera3D& camera,
                       const Texture2D& glowTex,
                       float animTime) {
    for (const FleetShip& fs : cs.fleet) {
        if (fs.visible) {
            drawAlienShipModel(fs.ship, alienModel, hasAlienModel, isAlienUfoGlb, camera, glowTex, animTime);
        }
    }
    if (cs.bossVisible) {
        drawAlienBossModel(boss, bossModel, hasBossModel, camera, glowTex, animTime);
    }

    beginGlow();
    // Rift glow: the jump point brightens before the first ship drops out.
    const float rift = smooth01((cs.t - 0.5f) / 2.0f) * (1.0f - smooth01((cs.t - 2.9f) / 1.2f));
    if (rift > 0.0f) {
        const float flicker = 0.9f + 0.1f * std::sin(animTime * 31.0f);
        DrawBillboard(camera, glowTex, cs.anchor, 150.0f * rift * flicker,
                      {90, 160, 255, static_cast<unsigned char>(150.0f * rift)});
        DrawBillboard(camera, glowTex, cs.anchor, 46.0f * rift * flicker,
                      {225, 240, 255, static_cast<unsigned char>(220.0f * rift)});
    }
    const Vector3 back = Vector3Scale(cs.fwd, -1.0f);
    const Vector3 exitBack = Vector3Normalize({-cs.fwd.x, -0.28f, -cs.fwd.z});
    for (const FleetShip& fs : cs.fleet) {
        if (fs.visible) {
            const bool leaving = fs.departAt >= 0.0f && cs.t > fs.departAt;
            drawJumpStreak(camera, glowTex, toRayVec(fs.ship.position), leaving ? exitBack : back,
                           fs.streak, 2.6f, {70, 150, 255, 255});
        }
    }
    if (cs.bossVisible) {
        drawJumpStreak(camera, glowTex, toRayVec(boss.position), back, cs.bossStreak * 1.5f, 15.0f,
                       {255, 90, 140, 255});
    }
    endGlow();
}

void drawCutsceneOverlay(const FleetCutscene& cs, int w, int h) {
    // Single soft bloom when the mothership lands (kept dim so it never strobes).
    if (cs.bossArrived) {
        const float flash = std::exp(-4.5f * (cs.t - cs.bossAt));
        DrawRectangle(0, 0, w, h, {205, 225, 255, static_cast<unsigned char>(95.0f * flash)});
    }

    const float bars = smooth01(cs.t / 0.5f) * (1.0f - smooth01((cs.t - (cs.endAt - 0.6f)) / 0.6f));
    const int barH = static_cast<int>(static_cast<float>(h) * 0.115f * bars);
    DrawRectangle(0, 0, w, barH, BLACK);
    DrawRectangle(0, h - barH, w, barH, BLACK);
    if (bars < 0.95f) {
        return;
    }

    const GamePhase& phase = kPhases[cs.phase];
    const Color accent = cs.hasBoss ? Color{255, 105, 125, 255} : Color{110, 220, 255, 255};
    auto centered = [w](const char* text, int y, int size, Color color, float alpha) {
        color.a = static_cast<unsigned char>(255.0f * std::clamp(alpha, 0.0f, 1.0f));
        hudText(text, w / 2 - hudMeasure(text, size) / 2, y, size, color);
    };

    if (cs.t < cs.titleAt) {
        const float a = smooth01((cs.t - 0.6f) / 0.3f) * (1.0f - smooth01((cs.t - (cs.titleAt - 0.4f)) / 0.3f));
        const char* alert = (cs.t < FleetCutscene::kCutToFleet) ? "WARNING: HYPERSPACE SIGNATURES DETECTED"
                                                                : "MULTIPLE CONTACTS INBOUND";
        centered(alert, h - barH / 2 - 11, 22, accent, a);
    } else {
        const float a = smooth01((cs.t - cs.titleAt) / 0.4f) * (1.0f - smooth01((cs.t - (cs.titleAt + 2.1f)) / 0.5f));
        const int ty = h - barH - 150;
        centered(TextFormat("PHASE %s", phase.numeral), ty, 24, accent, a);
        centered(phase.title, ty + 30, 56, RAYWHITE, a);
        centered(phase.subtitle, ty + 94, 20, {190, 205, 225, 255}, a);
    }
    const char* skip = "[ENTER] Skip";
    hudText(skip, w - hudMeasure(skip, 16) - 24, barH / 2 - 8, 16, {150, 165, 185, 220});
}

void resetShip(PlayerShip& ship, const SimulationScene& scene) {
    if (!scene.clusterHubs.empty()) {
        const Vec3& h = scene.clusterHubs[0];
        ship.position = {
            std::clamp(h.x, -860.0f, 860.0f),
            std::clamp(h.y + 25.0f, -860.0f, 860.0f),
            std::clamp(h.z - 165.0f, -860.0f, 860.0f),
        };
    } else {
        ship.position = {0.0f, 20.0f, -260.0f};
    }
    ship.velocity = {0.0f, 0.0f, 0.0f};
    ship.yaw = 0.0f;
    ship.pitch = -0.08f;
    ship.bank = 0.0f;
    ship.turnRateSmooth = 0.0f;
    ship.shield = 100.0f;
    ship.invulnTimer = 0.0f;
    ship.impactTimer = 0.0f;
    ship.muzzleFlashTimer = 0.0f;
    ship.fireCooldown = 0.0f;
    ship.empCooldown = 0.0f;
    ship.missileCooldown = 0.0f;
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
        turnInput += std::clamp(mouseDelta.x * 0.09f, -1.0f, 1.0f);
        turnInput = std::clamp(turnInput, -1.0f, 1.0f);
    }

    ship.turnRateSmooth += (turnInput - ship.turnRateSmooth) * std::min(1.0f, 14.0f * dt);
    ship.bank += (ship.turnRateSmooth * 0.65f - ship.bank) * std::min(1.0f, 9.0f * dt);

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
    if (ship.muzzleFlashTimer > 0.0f) {
        ship.muzzleFlashTimer = std::max(0.0f, ship.muzzleFlashTimer - dt);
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
    if (ship.missileCooldown > 0.0f) {
        ship.missileCooldown = std::max(0.0f, ship.missileCooldown - dt);
    }
}

void drawShipModel(const PlayerShip& ship,
                   Model* omenModel,
                   bool hasOmenModel,
                   const Camera3D& camera,
                   const Texture2D& glowTex,
                   float animTime) {
    const Vector3 fwd = Vector3Normalize(ship.forward());
    const Vector3 baseLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
    const Vector3 baseUp = Vector3CrossProduct(fwd, baseLeft);

    const float cb = std::cos(ship.bank);
    const float sb = std::sin(ship.bank);
    const Vector3 left = Vector3Add(Vector3Scale(baseLeft, cb), Vector3Scale(baseUp, sb));
    const Vector3 up = Vector3CrossProduct(fwd, left);

    const bool boosting = (IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT)) && IsKeyDown(KEY_W);
    const float pulse = 0.88f + 0.12f * std::sin(animTime * 48.0f);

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
        beginGlow();
        if (IsKeyDown(KEY_W)) {
            const float flameLen = (boosting ? 9.2f : 6.0f) * pulse;
            const float flameRad = boosting ? 2.1f : 1.7f;
            const Vector3 exhaust = Vector3Add(thruster, Vector3Scale(fwd, -flameLen));
            DrawCylinderEx(thruster, exhaust, flameRad, 0.15f, 10,
                           boosting ? Color{95, 225, 255, 220} : Color{255, 140, 40, 200});
            DrawCylinderEx(thruster, Vector3Add(thruster, Vector3Scale(fwd, -flameLen * 0.62f)),
                           flameRad * 0.55f, 0.08f, 8, {205, 248, 255, 255});
            DrawBillboard(camera, glowTex, thruster, (boosting ? 13.5f : 10.0f) * pulse,
                          boosting ? Color{140, 235, 255, 230} : Color{120, 210, 255, 200});
        } else {
            DrawBillboard(camera, glowTex, thruster, 5.5f * pulse, {90, 170, 255, 130});  // idle engine glow
        }
        if (ship.muzzleFlashTimer > 0.0f) {
            const float mf = std::clamp(ship.muzzleFlashTimer / 0.06f, 0.0f, 1.0f);
            const Vector3 shipTail = Vector3Add(ship.position, Vector3Scale(fwd, -2.5f));
            for (int side : {-1, 1}) {
                const Vector3 muzzle = Vector3Add(shipTail, Vector3Scale(left, static_cast<float>(side) * 5.6f));
                DrawBillboard(camera, glowTex, muzzle, 11.0f * mf, {150, 245, 255, static_cast<unsigned char>(220.0f * mf)});
            }
        }
        endGlow();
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
                     bool paused,
                     bool audioOn) {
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
    hudText(TextFormat("Mode [M]: %s", distModeName(distMode)),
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

    hudText(TextFormat("HUD [C] | Mouse [L] | Audio [U]: %s | Pause [P]",
                        audioOn ? "ON" : "MUTED"),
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
                     float missileCooldown,
                     std::size_t missileTargetCount,
                     float overdriveTimer,
                     float scoreSurgeTimer,
                     std::size_t activeBolts) {
    const int w = 264;
    const int h = 194;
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

    // Blaster cadence readiness bar
    const float maxFireCd = (overdriveTimer > 0.0f) ? 0.055f : 0.11f;
    const float readyFrac = 1.0f - std::clamp(fireCooldown / maxFireCd, 0.0f, 1.0f);
    hudText(TextFormat("BLASTER %s  |  Bolts: %zu",
                        (fireCooldown <= 0.005f) ? "RDY" : "CYC",
                        activeBolts),
             x + 12, y + 106, 14, (overdriveTimer > 0.0f) ? Color{80, 245, 255, 255} : LIGHTGRAY);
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

    // Multi-lock Salvo Missiles readiness bar (max cooldown 3.5s)
    constexpr float kMissileMaxCd = 3.5f;
    const float misFrac = 1.0f - std::clamp(missileCooldown / kMissileMaxCd, 0.0f, 1.0f);
    const bool misReady = (missileCooldown <= 0.01f);
    hudText(misReady ? TextFormat("SALVO [T/MMB]: %zu LOCK", missileTargetCount)
                     : TextFormat("SALVO [T/MMB]: %.1fs", missileCooldown),
             x + 12, y + 162, 14, misReady ? Color{255, 195, 70, 255} : GRAY);
    drawProgressBar(x + 178, y + 165, w - 190, 8, misFrac,
                    misReady ? Color{255, 195, 70, 255} : Color{135, 105, 65, 220},
                    {20, 30, 48, 220});

    // Active Power-Up buff pills just below combat panel
    int buffY = y + h + 8;
    if (overdriveTimer > 0.0f) {
        drawHudFrame(x, buffY, w, 30, {80, 240, 255, 235}, 185);
        hudText(TextFormat("OVERDRIVE  %.1fs", overdriveTimer), x + 10, buffY + 7, 14, {90, 245, 255, 255});
        drawProgressBar(x + 148, buffY + 10, w - 160, 9, overdriveTimer / 8.0f, {80, 240, 255, 255}, {20, 30, 48, 220});
        buffY += 36;
    }
    if (scoreSurgeTimer > 0.0f) {
        drawHudFrame(x, buffY, w, 30, GOLD, 185);
        hudText(TextFormat("2X SCORE   %.1fs", scoreSurgeTimer), x + 10, buffY + 7, 14, GOLD);
        drawProgressBar(x + 148, buffY + 10, w - 160, 9, scoreSurgeTimer / 10.0f, GOLD, {20, 30, 48, 220});
    }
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
    if (distMode != DistributionMode::Uniform && !scene.clusterHubs.empty()) {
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
        ? TextFormat("PHASE %s  |  WAVE %d  |  PLANETS %d/%d  |  ARCADE [G]",
                     kPhases[phaseIndexForWave(wave)].numeral, wave, collected, coresTotal)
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
                       const AlienBoss& boss,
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

    if (boss.active) {
        const Vector3 bWorld = toRayVec(boss.position);
        const Vector3 toBoss = Vector3Subtract(bWorld, camera.position);
        if (Vector3DotProduct(toBoss, camFwd) > 0.0f) {
            const Vector2 scr = GetWorldToScreen(bWorld, camera);
            if (scr.x >= 30.0f && scr.x <= static_cast<float>(screenW) - 30.0f &&
                scr.y >= 30.0f && scr.y <= static_cast<float>(screenH) - 30.0f) {
                const float dist = Vector3Distance(ship.position, bWorld);
                const Color bossCol{255, 95, 70, 245};
                DrawPolyLines({scr.x, scr.y}, 4, 22.0f, 45.0f, bossCol);
                hudText(TextFormat("MOTHERSHIP %.0fu [%d/%d]", dist, boss.hp, boss.maxHp),
                        static_cast<int>(scr.x) + 24, static_cast<int>(scr.y) - 7, 14, bossCol);
            }
        }
    }
}

bool computeScreenDirToWorld(const Vector3& worldPos,
                             const Camera3D& camera,
                             int screenW,
                             int screenH,
                             Vector2& outDir) {
    const Vector3 camFwd = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const Vector3 camRight = Vector3Normalize(Vector3CrossProduct(camFwd, camera.up));
    const Vector3 camUp = Vector3Normalize(Vector3CrossProduct(camRight, camFwd));

    const Vector3 toTarget = Vector3Subtract(worldPos, camera.position);
    const float zProj = Vector3DotProduct(toTarget, camFwd);
    const float xProj = Vector3DotProduct(toTarget, camRight);
    const float yProj = Vector3DotProduct(toTarget, camUp);

    const float dx = xProj;
    const float dy = -yProj;
    const float len = std::hypot(dx, dy);
    outDir = (len > 1e-4f) ? Vector2{dx / len, dy / len} : Vector2{0.0f, 1.0f};

    if (zProj > 0.0f) {
        const Vector2 scr = GetWorldToScreen(worldPos, camera);
        if (scr.x >= 30.0f && scr.x <= static_cast<float>(screenW) - 30.0f &&
            scr.y >= 30.0f && scr.y <= static_cast<float>(screenH) - 30.0f) {
            return false;  // On-screen
        }
    }
    return true;  // Off-screen
}

void drawHudChevron(Vector2 pos, Vector2 dir, float size, Color fill, Color outline) {
    const Vector2 perp{-dir.y, dir.x};
    const Vector2 tip = Vector2Add(pos, Vector2Scale(dir, size));
    const Vector2 tailCenter = Vector2Subtract(pos, Vector2Scale(dir, size * 0.55f));
    const Vector2 left = Vector2Subtract(tailCenter, Vector2Scale(perp, size * 0.72f));
    const Vector2 right = Vector2Add(tailCenter, Vector2Scale(perp, size * 0.72f));
    const Vector2 notch = Vector2Subtract(pos, Vector2Scale(dir, size * 0.15f));

    DrawTriangle(tip, left, notch, fill);
    DrawTriangle(tip, notch, right, fill);
    DrawLineEx(left, tip, 1.5f, outline);
    DrawLineEx(tip, right, 1.5f, outline);
}

void drawOffscreenIndicators(const PlayerShip& ship,
                             const Camera3D& camera,
                             const std::vector<DataCore>& cores,
                             const std::vector<AlienShip>& aliens,
                             const AlienBoss& boss,
                             float animTime,
                             int screenW,
                             int screenH) {
    const Vector2 center{static_cast<float>(screenW) * 0.5f, static_cast<float>(screenH) * 0.5f};
    const float rx = std::min(static_cast<float>(screenW) * 0.34f, 410.0f);
    const float ry = std::min(static_cast<float>(screenH) * 0.31f, 270.0f);
    const float pulse = 0.78f + 0.22f * std::sin(animTime * 6.5f);

    auto placeOnRing = [center, rx, ry](Vector2 dir) -> Vector2 {
        return {center.x + dir.x * rx, center.y + dir.y * ry};
    };

    auto drawLabelInward = [](Vector2 anchor, Vector2 dir, const char* text, int fontSize, Color col) {
        const int tw = hudMeasure(text, fontSize);
        const Vector2 inward{anchor.x - dir.x * 26.0f, anchor.y - dir.y * 22.0f};
        const int tx = static_cast<int>(inward.x) - tw / 2;
        const int ty = static_cast<int>(inward.y) - fontSize / 2;
        hudText(text, tx, ty, fontSize, col);
    };

    // 1. Off-screen Salvage Planets (highlight nearest with label, others as crisp pips)
    int nearestPlanetIdx = -1;
    float nearestPlanetDist = 1e30f;
    for (std::size_t i = 0; i < cores.size(); ++i) {
        if (cores[i].collected) {
            continue;
        }
        Vector2 dir{};
        if (computeScreenDirToWorld(toRayVec(cores[i].position), camera, screenW, screenH, dir)) {
            const float d = Vector3Distance(ship.position, toRayVec(cores[i].position));
            if (d < nearestPlanetDist) {
                nearestPlanetDist = d;
                nearestPlanetIdx = static_cast<int>(i);
            }
        }
    }
    for (std::size_t i = 0; i < cores.size(); ++i) {
        if (cores[i].collected) {
            continue;
        }
        Vector2 dir{};
        if (!computeScreenDirToWorld(toRayVec(cores[i].position), camera, screenW, screenH, dir)) {
            continue;
        }
        const Vector2 pos = placeOnRing(dir);
        const bool isNearest = (static_cast<int>(i) == nearestPlanetIdx);
        const Color goldFill{255, 210, 65, isNearest ? static_cast<unsigned char>(225 * pulse) : static_cast<unsigned char>(135)};
        const Color goldEdge{255, 240, 170, isNearest ? static_cast<unsigned char>(245) : static_cast<unsigned char>(165)};
        drawHudChevron(pos, dir, isNearest ? 11.5f : 7.5f, goldFill, goldEdge);
        if (isNearest) {
            drawLabelInward(pos, dir, TextFormat("PLANET %.0fu", nearestPlanetDist), 12, GOLD);
        }
    }

    // 2. Off-screen Alien Interceptors (closest 6 chevrons, label closest 2)
    struct OffscreenThreat {
        float dist;
        Vector2 dir;
    };
    std::vector<OffscreenThreat> threats;
    for (const AlienShip& alien : aliens) {
        if (!alien.alive) {
            continue;
        }
        Vector2 dir{};
        if (computeScreenDirToWorld(toRayVec(alien.position), camera, screenW, screenH, dir)) {
            threats.push_back({Vector3Distance(ship.position, toRayVec(alien.position)), dir});
        }
    }
    std::sort(threats.begin(), threats.end(), [](const OffscreenThreat& a, const OffscreenThreat& b) {
        return a.dist < b.dist;
    });
    const std::size_t maxShown = std::min<std::size_t>(threats.size(), 6);
    for (std::size_t i = 0; i < maxShown; ++i) {
        const Vector2 pos = placeOnRing(threats[i].dir);
        const Color alienFill{255, 70, 130, static_cast<unsigned char>(215 * pulse)};
        const Color alienEdge{255, 165, 195, 240};
        drawHudChevron(pos, threats[i].dir, (i < 2) ? 11.5f : 8.5f, alienFill, alienEdge);
        if (i < 2) {
            drawLabelInward(pos, threats[i].dir, TextFormat("UFO %.0fu", threats[i].dist), 12, {255, 110, 155, 240});
        }
    }

    // 3. Off-screen Wave 5+ Mothership Boss
    if (boss.active) {
        Vector2 dir{};
        if (computeScreenDirToWorld(toRayVec(boss.position), camera, screenW, screenH, dir)) {
            const Vector2 pos = placeOnRing(dir);
            const float dist = Vector3Distance(ship.position, toRayVec(boss.position));
            const Color bossFill{255, 75, 55, static_cast<unsigned char>(235 * pulse)};
            const Color bossEdge{255, 200, 135, 250};
            drawHudChevron(pos, dir, 15.0f, bossFill, bossEdge);
            drawHudChevron(Vector2Subtract(pos, Vector2Scale(dir, 9.0f)), dir, 10.0f,
                           {255, 140, 65, static_cast<unsigned char>(190 * pulse)}, bossEdge);
            drawLabelInward(Vector2Subtract(pos, Vector2Scale(dir, 6.0f)), dir,
                            TextFormat("BOSS %.0fu", dist), 13, {255, 120, 90, 255});
        }
    }
}

void drawShieldHitArcs(const std::vector<ShieldHitArc>& hitArcs,
                       const Camera3D& camera,
                       int screenW,
                       int screenH) {
    if (hitArcs.empty()) {
        return;
    }
    const Vector3 camFwd = Vector3Normalize(Vector3Subtract(camera.target, camera.position));
    const Vector3 camRight = Vector3Normalize(Vector3CrossProduct(camFwd, camera.up));
    const Vector3 camUp = Vector3Normalize(Vector3CrossProduct(camRight, camFwd));
    const Vector2 center{static_cast<float>(screenW) * 0.5f, static_cast<float>(screenH) * 0.5f};

    for (const ShieldHitArc& arc : hitArcs) {
        const Vector3 d = toRayVec(arc.dirFromShip);
        const float dx = Vector3DotProduct(d, camRight);
        const float dy = -Vector3DotProduct(d, camUp);
        const float dz = Vector3DotProduct(d, camFwd);
        const float len = std::hypot(dx, dy);
        // If hit head-on, show top arc; if hit from dead behind, show bottom arc
        const Vector2 scrDir = (len > 0.08f)
                                   ? Vector2{dx / len, dy / len}
                                   : Vector2{0.0f, (dz >= 0.0f) ? -1.0f : 1.0f};
        const float angleDeg = std::atan2(scrDir.y, scrDir.x) * RAD2DEG;
        const float frac = std::clamp(arc.timer / std::max(0.01f, arc.maxTime), 0.0f, 1.0f);
        const float span = arc.heavy ? 36.0f : 25.0f;

        const unsigned char glowAlpha = static_cast<unsigned char>(115.0f * frac);
        const unsigned char coreAlpha = static_cast<unsigned char>(235.0f * frac);
        const Color glowCol = arc.heavy ? Color{255, 70, 45, glowAlpha} : Color{255, 75, 130, glowAlpha};
        const Color coreCol = arc.heavy ? Color{255, 95, 65, coreAlpha} : Color{255, 105, 165, coreAlpha};

        DrawRing(center, 100.0f, 122.0f, angleDeg - span, angleDeg + span, 14, glowCol);
        DrawRing(center, 107.0f, 116.0f, angleDeg - span * 0.85f, angleDeg + span * 0.85f, 14, coreCol);
    }
}

void drawMultiLockDiamonds(const std::vector<MissileTarget>& targets,
                           const std::vector<PowerUp>& powerUps,
                           const PlayerShip& ship,
                           const Camera3D& camera,
                           bool missileReady,
                           int screenW,
                           int screenH) {
    const Vector3 camFwd = Vector3Normalize(Vector3Subtract(camera.target, camera.position));

    if (missileReady) {
        for (std::size_t i = 0; i < targets.size(); ++i) {
            const Vector3 tWorld = toRayVec(targets[i].pos);
            if (Vector3DotProduct(Vector3Subtract(tWorld, camera.position), camFwd) <= 0.0f) {
                continue;
            }
            const Vector2 scr = GetWorldToScreen(tWorld, camera);
            if (scr.x < 24.0f || scr.x > static_cast<float>(screenW) - 24.0f ||
                scr.y < 24.0f || scr.y > static_cast<float>(screenH) - 24.0f) {
                continue;
            }
            const Color col = (targets[i].kind == MissileTargetKind::Asteroid)
                                  ? Color{255, 195, 75, 200}
                                  : Color{255, 120, 75, 235};
            DrawPolyLines(scr, 4, 15.0f, 0.0f, col);
            hudText(TextFormat("M%zu", i + 1), static_cast<int>(scr.x) - 8,
                    static_cast<int>(scr.y) - 25, 12, col);
        }
    }

    for (const PowerUp& pu : powerUps) {
        const Vector3 pWorld = toRayVec(pu.position);
        if (Vector3DotProduct(Vector3Subtract(pWorld, camera.position), camFwd) <= 0.0f) {
            continue;
        }
        const float dist = Vector3Distance(ship.position, pWorld);
        if (dist > 320.0f) {
            continue;
        }
        const Vector2 scr = GetWorldToScreen(pWorld, camera);
        if (scr.x < 24.0f || scr.x > static_cast<float>(screenW) - 24.0f ||
            scr.y < 24.0f || scr.y > static_cast<float>(screenH) - 24.0f) {
            continue;
        }
        const Color col = powerUpColor(pu.kind);
        DrawPolyLines(scr, 4, 12.0f, 45.0f, col);
        hudText(TextFormat("%s %.0fu", powerUpLabel(pu.kind), dist),
                static_cast<int>(scr.x) + 14, static_cast<int>(scr.y) - 6, 12, col);
    }
}

void drawBossHealthBar(const AlienBoss& boss, int screenW, bool chaseCamera) {
    if (!boss.active) {
        return;
    }
    const int barW = 420;
    const int barH = 44;
    const int x = screenW / 2 - barW / 2;
    const int y = chaseCamera ? 116 : 138;  // below the wave label (and orbit / pause label)
    const bool phase2 = (boss.hp * 100 <= boss.maxHp * 65);
    const Color accent = phase2 ? Color{255, 65, 95, 255} : Color{255, 135, 65, 255};

    drawHudFrame(x, y, barW, barH, accent, 200);
    const char* title = phase2 ? "ALIEN MOTHERSHIP  [ENRAGED]" : "ALIEN MOTHERSHIP";
    hudText(title, x + 12, y + 6, 14, accent);
    const char* hpStr = TextFormat("%d / %d", boss.hp, boss.maxHp);
    hudText(hpStr, x + barW - 12 - hudMeasure(hpStr, 14), y + 6, 14, RAYWHITE);
    drawProgressBar(x + 12, y + 25, barW - 24, 10,
                    static_cast<float>(boss.hp) / static_cast<float>(std::max(1, boss.maxHp)),
                    accent, {30, 12, 20, 225});
}

void drawProximityRadar(const PlayerShip& ship,
                        const SimulationScene& scene,
                        const std::vector<DataCore>& cores,
                        const std::vector<AlienShip>& aliens,
                        const AlienBoss& boss,
                        const std::vector<PowerUp>& powerUps,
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
    if (distMode != DistributionMode::Uniform && !scene.clusterHubs.empty()) {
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
        if (boss.active) {
            const float dx = boss.position.x - ship.position.x;
            const float dz = boss.position.z - ship.position.z;
            const float localRight = dx * rightX + dz * rightZ;
            const float localFwd = dx * fwdX + dz * fwdZ;
            const float len = std::sqrt(localRight * localRight + localFwd * localFwd);
            if (len > 1e-3f) {
                const float rPlot = std::min(scopeRadius - 4.0f, (len / kRadarRange) * scopeRadius);
                const float bx = static_cast<float>(cx) + (localRight / len) * rPlot;
                const float by = static_cast<float>(cy) - (localFwd / len) * rPlot;
                DrawPoly({bx, by}, 4, 6.5f, 45.0f, {255, 85, 55, 255});
                DrawPolyLines({bx, by}, 4, 8.0f, 45.0f, GOLD);
            }
        }
    }

    for (const PowerUp& pu : powerUps) {
        const float dx = pu.position.x - ship.position.x;
        const float dz = pu.position.z - ship.position.z;
        const float localRight = dx * rightX + dz * rightZ;
        const float localFwd = dx * fwdX + dz * fwdZ;
        const float len = std::sqrt(localRight * localRight + localFwd * localFwd);
        if (len > 1e-3f && len <= kRadarRange * 2.2f) {
            const float rPlot = std::min(scopeRadius - 4.0f, (len / kRadarRange) * scopeRadius);
            const float bx = static_cast<float>(cx) + (localRight / len) * rPlot;
            const float by = static_cast<float>(cy) - (localFwd / len) * rPlot;
            DrawPoly({bx, by}, 4, 3.8f, 0.0f, powerUpColor(pu.kind));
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
    const char* row1 = "WASD Fly | Q/E Elev | Shift Boost | Mouse (L) | LMB/Space Fire | T/MMB Missiles | X/RMB EMP";
    const char* row2 = "U Audio | K/1-5 Skin | G Mode | TAB Solver | M Scatter | V Grid | C HUD | J Phase | P Pause | R Reset";
    const int fontSize = 13;
    const int w1 = hudMeasure(row1, fontSize);
    const int w2 = hudMeasure(row2, fontSize);
    const int padX = 16;
    const int barW = std::max(w1, w2) + padX * 2;
    const int barH = 48;
    const int gapLeft = 322;
    const int gapRight = screenW - 230;
    const int y = screenH - barH - 16;

    if (gapRight - gapLeft >= barW) {
        int x = screenW / 2 - barW / 2;
        if (x < gapLeft) x = gapLeft;
        if (x + barW > gapRight) x = gapRight - barW;
        drawHudFrame(x, y, barW, barH, {75, 125, 185, 200}, 195);
        hudText(row1, x + (barW - w1) / 2, y + 7, fontSize, {215, 232, 250, 255});
        hudText(row2, x + (barW - w2) / 2, y + 26, fontSize, {165, 195, 225, 245});
    } else if (gapRight - gapLeft >= 360) {
        const char* c1 = "WASD Fly | LMB Fire | T/MMB Missiles | X/RMB EMP";
        const char* c2 = "U Audio | K Skin | G Mode | TAB Solver | R Reset";
        const int cw1 = hudMeasure(c1, 12);
        const int cw2 = hudMeasure(c2, 12);
        const int cbW = std::max(cw1, cw2) + 20;
        if (gapRight - gapLeft >= cbW) {
            const int cx = (gapLeft + gapRight - cbW) / 2;
            drawHudFrame(cx, y, cbW, barH, {75, 125, 185, 200}, 195);
            hudText(c1, cx + (cbW - cw1) / 2, y + 7, 12, {215, 232, 250, 255});
            hudText(c2, cx + (cbW - cw2) / 2, y + 26, 12, {165, 195, 225, 245});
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
        // raylib's default set is ASCII only; any glyph not listed here renders as '?'
        std::vector<int> codepoints;
        for (int c = 32; c <= 126; ++c) {
            codepoints.push_back(c);
        }
        codepoints.push_back(0x2014);  // em dash, used in banner text
        gHudFont = LoadFontEx(fontPath.c_str(), 64, codepoints.data(),
                              static_cast<int>(codepoints.size()));
        if (gHudFont.texture.id != 0) {
            GenTextureMipmaps(&gHudFont.texture);
            SetTextureFilter(gHudFont.texture, TEXTURE_FILTER_TRILINEAR);
            gHasHudFont = true;
        }
    }
    rlSetClipPlanes(0.5, 6500.0);
    SetTargetFPS(0);  // Uncapped so broad-phase CPU speed differences show directly in FPS
    DisableCursor();

    InitAudioDevice();
    SoundBank sfx;
    sfx.init();

    SimulationConfig simCfg;
    simCfg.bodyCount = 3000;
    simCfg.clusterCount = 4;
    simCfg.clusterStdDev = 26.0f;

    DistributionMode distMode = DistributionMode::Mixed;
    SolverKind solver = SolverKind::OctreeMode;

    SimulationScene scene = generateScene(simCfg, distMode);

    Octree octree(simCfg.worldBounds, OctreeConfig{16, 7});
    UniformGrid3D grid32(simCfg.worldBounds, {32});
    UniformGrid3D grid64(simCfg.worldBounds, {64});

    PlayerShip ship;
    resetShip(ship, scene);

    bool chaseCamera = true;
    bool showWireframes = false;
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
    std::vector<ShockRing> shockRings;
    std::vector<ShieldHitArc> shieldHitArcs;
    std::vector<ShipTrailSample> shipTrail;
    float shipTrailTimer = 0.0f;
    float animTime = 0.0f;
    float cameraShake = 0.0f;
    std::vector<uint32_t> boltCandidates;
    std::vector<uint32_t> empCandidates;
    std::vector<uint32_t> missileCandidates;
    std::vector<HomingMissile> missiles;
    std::vector<MissileTarget> missileTargets;
    std::vector<PowerUp> powerUps;
    std::vector<DataCore> dataCores;
    EmpWave empWave;
    float overdriveTimer = 0.0f;
    float scoreSurgeTimer = 0.0f;

    // 180 local 3D space-dust motes that wrap seamlessly around the camera for velocity streaks
    std::vector<Vector3> dustMotes;
    {
        std::uniform_real_distribution<float> dustDist(-140.0f, 140.0f);
        dustMotes.reserve(180);
        for (int i = 0; i < 180; ++i) {
            dustMotes.push_back({dustDist(fxRng), dustDist(fxRng), dustDist(fxRng)});
        }
    }

    int wave = 1;
    int score = 0;
    int highScore = 0;
    int destroyedCount = 0;
    int coresSalvaged = 0;
    int combo = 1;
    float comboTimer = 0.0f;
    float hitMarkerTimer = 0.0f;
    float bannerTimer = 2.6f;
    std::string bannerText = "DEEP SPACE SECTOR — SALVAGE PLANETS OUTSIDE CLUSTERS";
    Color bannerColor = GOLD;

    spawnDataCores(dataCores, scene, simCfg, distMode, 5, fxRng);

    // Precompute 64 deterministic base asteroid orientations + smooth per-frame tumble table
    std::array<Matrix, 64> rockBaseRotTable{};
    std::array<Matrix, 64> rockRotTable{};
    for (std::size_t i = 0; i < rockBaseRotTable.size(); ++i) {
        const float rx = static_cast<float>((i * 37) % 360) * DEG2RAD;
        const float ry = static_cast<float>((i * 73) % 360) * DEG2RAD;
        const float rz = static_cast<float>((i * 113) % 360) * DEG2RAD;
        rockBaseRotTable[i] = MatrixRotateXYZ({rx, ry, rz});
        rockRotTable[i] = rockBaseRotTable[i];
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

    // Planet shaders, atmospheric Fresnel mesh & translucent planetary ring mesh
    Shader planetShader = LoadShaderFromMemory(kShipVS, kPlanetFS);
    planetShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(planetShader, "mvp");
    planetShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(planetShader, "matModel");
    const int planetViewPosLoc = GetShaderLocation(planetShader, "viewPos");
    const int planetFogColorLoc = GetShaderLocation(planetShader, "fogColor");
    const int planetFogDensityLoc = GetShaderLocation(planetShader, "fogDensity");
    const int planetTimeLoc = GetShaderLocation(planetShader, "uTime");
    const int planetRimColorLoc = GetShaderLocation(planetShader, "rimColor");
    SetShaderValue(planetShader, planetFogColorLoc, &fogColor, SHADER_UNIFORM_VEC3);

    Shader ringShader = LoadShaderFromMemory(kShipVS, kRingFS);
    ringShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(ringShader, "mvp");
    ringShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(ringShader, "matModel");
    const int ringViewPosLoc = GetShaderLocation(ringShader, "viewPos");
    const int ringFogColorLoc = GetShaderLocation(ringShader, "fogColor");
    const int ringFogDensityLoc = GetShaderLocation(ringShader, "fogDensity");
    const int ringTimeLoc = GetShaderLocation(ringShader, "uTime");
    SetShaderValue(ringShader, ringFogColorLoc, &fogColor, SHADER_UNIFORM_VEC3);

    Mesh planetMesh = GenMeshSphere(1.0f, 28, 24);
    Mesh planetRingMesh = createRingMesh(1.36f, 2.08f, 48);
    Material ringMat = LoadMaterialDefault();
    ringMat.shader = ringShader;
    std::array<Texture2D, 3> planetTextures{};
    std::array<Material, 3> planetMats{};
    const char* planetTexPaths[3] = {
        "assets/planets/planet_terran.png",
        "assets/planets/planet_gas_giant.png",
        "assets/planets/planet_ice.png",
    };
    for (std::size_t i = 0; i < 3; ++i) {
        planetMats[i] = LoadMaterialDefault();
        planetMats[i].shader = planetShader;
        const std::string resolvedPlanetTex = resolveAssetPath(planetTexPaths[i]);
        if (FileExists(resolvedPlanetTex.c_str())) {
            planetTextures[i] = LoadTexture(resolvedPlanetTex.c_str());
            SetTextureWrap(planetTextures[i], TEXTURE_WRAP_REPEAT);
            smoothTexture(planetTextures[i]);
            SetMaterialTexture(&planetMats[i], MATERIAL_MAP_DIFFUSE, planetTextures[i]);
        }
    }

    // Load Alien Interceptor 3D model: prefer blue_ufo.glb, fallback to custom alien.obj + alien_skin.png
    Shader alienShader = LoadShaderFromMemory(kShipVS, kAlienFS);
    alienShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(alienShader, "mvp");
    alienShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(alienShader, "matModel");
    alienShader.locs[SHADER_LOC_MAP_EMISSION] = GetShaderLocation(alienShader, "emissiveTex");
    const int alienViewPosLoc = GetShaderLocation(alienShader, "viewPos");
    const int alienFogColorLoc = GetShaderLocation(alienShader, "fogColor");
    const int alienFogDensityLoc = GetShaderLocation(alienShader, "fogDensity");
    const int alienTimeLoc = GetShaderLocation(alienShader, "uTime");
    const int alienHasEmissiveLoc = GetShaderLocation(alienShader, "hasEmissive");
    SetShaderValue(alienShader, alienFogColorLoc, &fogColor, SHADER_UNIFORM_VEC3);

    Model alienModel{};
    bool hasAlienModel = false;
    bool isAlienUfoGlb = false;
    Texture2D alienSkinTex{};
    const std::string resolvedUfoGlb = resolveAssetPath("assets/alien/blue_ufo.glb");
    const std::string resolvedAlienObj = resolveAssetPath("assets/alien/alien.obj");
    if (FileExists(resolvedUfoGlb.c_str())) {
        alienModel = LoadModel(resolvedUfoGlb.c_str());
        if (alienModel.meshCount > 0) {
            hasAlienModel = true;
            isAlienUfoGlb = true;
            float hasEmissiveVal = 0.0f;
            for (int m = 0; m < alienModel.materialCount; ++m) {
                smoothTexture(alienModel.materials[m].maps[MATERIAL_MAP_DIFFUSE].texture);
                if (alienModel.materials[m].maps[MATERIAL_MAP_EMISSION].texture.id > 1) {
                    smoothTexture(alienModel.materials[m].maps[MATERIAL_MAP_EMISSION].texture);
                    hasEmissiveVal = 1.0f;
                }
                alienModel.materials[m].shader = alienShader;
            }
            SetShaderValue(alienShader, alienHasEmissiveLoc, &hasEmissiveVal, SHADER_UNIFORM_FLOAT);
        }
    } else if (FileExists(resolvedAlienObj.c_str())) {
        alienModel = LoadModel(resolvedAlienObj.c_str());
        if (alienModel.meshCount > 0) {
            hasAlienModel = true;
            float noEmissive = 0.0f;
            SetShaderValue(alienShader, alienHasEmissiveLoc, &noEmissive, SHADER_UNIFORM_FLOAT);
            for (int m = 0; m < alienModel.materialCount; ++m) {
                alienModel.materials[m].shader = alienShader;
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

    // Wave 5+ Alien Mothership Boss shaders & GLB model (assets/boss/mothership.glb)
    Shader bossHullShader = LoadShaderFromMemory(kShipVS, kShipFS);
    bossHullShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(bossHullShader, "mvp");
    bossHullShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(bossHullShader, "matModel");
    const int bossHullViewPosLoc = GetShaderLocation(bossHullShader, "viewPos");
    const int bossHullFogColorLoc = GetShaderLocation(bossHullShader, "fogColor");
    const int bossHullFogDensityLoc = GetShaderLocation(bossHullShader, "fogDensity");
    SetShaderValue(bossHullShader, bossHullFogColorLoc, &fogColor, SHADER_UNIFORM_VEC3);

    Shader bossGlowShader = LoadShaderFromMemory(kShipVS, kBossGlowFS);
    bossGlowShader.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(bossGlowShader, "mvp");
    bossGlowShader.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocation(bossGlowShader, "matModel");
    const int bossGlowViewPosLoc = GetShaderLocation(bossGlowShader, "viewPos");
    const int bossGlowFogColorLoc = GetShaderLocation(bossGlowShader, "fogColor");
    const int bossGlowFogDensityLoc = GetShaderLocation(bossGlowShader, "fogDensity");
    const int bossGlowTimeLoc = GetShaderLocation(bossGlowShader, "uTime");
    SetShaderValue(bossGlowShader, bossGlowFogColorLoc, &fogColor, SHADER_UNIFORM_VEC3);

    Model bossModel{};
    bool hasBossModel = false;
    const std::string resolvedBossGlb = resolveAssetPath("assets/boss/mothership.glb");
    if (FileExists(resolvedBossGlb.c_str())) {
        bossModel = LoadModel(resolvedBossGlb.c_str());
        if (bossModel.meshCount > 0) {
            hasBossModel = true;
            for (int m = 0; m < bossModel.materialCount; ++m) {
                smoothTexture(bossModel.materials[m].maps[MATERIAL_MAP_DIFFUSE].texture);
                bossModel.materials[m].shader = bossHullShader;
            }
            // Restore Sketchfab GLTF emissive accents that LoadGLTF skips when no emissiveTexture exists
            if (bossModel.materialCount > 2) {
                bossModel.materials[2].shader = bossGlowShader;
                bossModel.materials[2].maps[MATERIAL_MAP_DIFFUSE].color = {255, 35, 55, 255};
            }
            if (bossModel.materialCount > 3) {
                bossModel.materials[3].shader = bossGlowShader;
                bossModel.materials[3].maps[MATERIAL_MAP_DIFFUSE].color = {50, 255, 85, 255};
            }
            if (bossModel.materialCount > 5) {
                bossModel.materials[5].shader = bossGlowShader;
                bossModel.materials[5].maps[MATERIAL_MAP_DIFFUSE].color = {255, 75, 25, 255};
            }
            if (bossModel.materialCount > 7) {
                bossModel.materials[7].shader = bossGlowShader;
                bossModel.materials[7].maps[MATERIAL_MAP_DIFFUSE].color = {255, 115, 25, 255};
            }
            if (bossModel.materialCount > 8) {
                bossModel.materials[8].maps[MATERIAL_MAP_DIFFUSE].color = {80, 130, 175, 125};
            }
            if (bossModel.materialCount > 10) {
                bossModel.materials[10].maps[MATERIAL_MAP_DIFFUSE].color = {110, 16, 22, 255};
            }
        }
    }

    AlienBoss boss;
    int bossesDestroyed = 0;
    FleetCutscene cutscene;
    int jumpToWave = 0;  // set by [J] to start the next phase immediately (0 = none)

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

    // Records which octree leaves / grid cells a query touches, to visualize spatial pruning
    auto captureQueryBoxes = [&](const AABB& empBox) {
        empWave.queriedBoxes.clear();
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
    };

    while (!WindowShouldClose()) {
        const float dt = std::min(GetFrameTime(), 0.05f);

        // Controls
        if (IsKeyPressed(KEY_TAB)) {
            solver = static_cast<SolverKind>((static_cast<int>(solver) + 1) % 4);
        }
        if (IsKeyPressed(KEY_M) && !cutscene.active) {
            distMode = nextDistMode(distMode);
            scene = generateScene(simCfg, distMode);
            bolts.clear();
            missiles.clear();
            powerUps.clear();
            alienBolts.clear();
            aliens.clear();
            sparks.clear();
            shockRings.clear();
            shieldHitArcs.clear();
            shipTrail.clear();
            empWave.timer = 0.0f;
            resetShip(ship, scene);
            snapCamera = true;
            spawnDataCores(dataCores, scene, simCfg, distMode, std::min(10, 4 + wave), fxRng);
            if (arcadeMode && wave >= 3) {
                spawnAlienSquadron(aliens, scene, simCfg, wave, score, fxRng);
            }
            if (arcadeMode && wave >= 5) {
                spawnAlienBoss(boss, scene, simCfg, wave, ship, fxRng);
            } else {
                boss.active = false;
            }
            bannerText = TextFormat("SECTOR MODE [M]: %s", distModeName(distMode));
            bannerColor = Color{110, 235, 255, 255};
            bannerTimer = 2.0f;
        }
        if (IsKeyPressed(KEY_V)) {
            showWireframes = !showWireframes;
        }
        if (IsKeyPressed(KEY_H)) {
            highlightCollisions = !highlightCollisions;
        }
        if (IsKeyPressed(KEY_F) && !cutscene.active) {
            chaseCamera = !chaseCamera;
        }
        if (IsKeyPressed(KEY_P)) {
            paused = !paused;
        }
        if (IsKeyPressed(KEY_C)) {
            compactHud = !compactHud;
        }
        if (IsKeyPressed(KEY_U)) {
            sfx.setMuted(!sfx.muted);
            bannerText = sfx.muted ? "AUDIO MUTED [U]" : "AUDIO ENABLED [U]";
            bannerColor = sfx.muted ? LIGHTGRAY : SKYBLUE;
            bannerTimer = 1.4f;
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
        if (IsKeyPressed(KEY_J) && arcadeMode && !paused && !gameOver && !cutscene.active) {
            // Demo shortcut: skip ahead to the next phase (after the last one, replay from Phase II).
            const std::size_t next = phaseIndexForWave(wave) + 1;
            jumpToWave = kPhases[next < kPhases.size() ? next : 1].firstWave;
        }
        if (IsKeyPressed(KEY_G) && !cutscene.active) {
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
            missiles.clear();
            powerUps.clear();
            alienBolts.clear();
            aliens.clear();
            sparks.clear();
            shockRings.clear();
            shieldHitArcs.clear();
            shipTrail.clear();
            empWave.timer = 0.0f;
            resetShip(ship, scene);
            snapCamera = true;
            ship.hullHits = 0;
            score = 0;
            destroyedCount = 0;
            aliensDestroyed = 0;
            bossesDestroyed = 0;
            boss.active = false;
            cutscene.active = false;
            jumpToWave = 0;
            coresSalvaged = 0;
            combo = 1;
            comboTimer = 0.0f;
            overdriveTimer = 0.0f;
            scoreSurgeTimer = 0.0f;
            gameOver = false;
            spawnDataCores(dataCores, scene, simCfg, distMode, 5, fxRng);
            bannerText = arcadeMode ? "WAVE 1: SALVAGE ALL PLANETS IN THE SECTOR" : "SANDBOX RESET";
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
        if (!paused) {
            animTime += dt;
            const std::array<Matrix, 4> spinMats = {
                MatrixRotateY(animTime * 0.26f),
                MatrixRotateX(-animTime * 0.33f),
                MatrixRotateZ(animTime * 0.21f),
                MatrixRotateY(-animTime * 0.29f),
            };
            for (std::size_t k = 0; k < rockRotTable.size(); ++k) {
                rockRotTable[k] = MatrixMultiply(spinMats[k & 3], rockBaseRotTable[k]);
            }
        }
        if (!paused && !gameOver) {
            stepSimulation(scene, simCfg, dt);
        }
        if (!gameOver && !cutscene.active) {
            updateShip(ship, simCfg.worldBounds, dt, mouseDelta, mouseLocked && chaseCamera);

            shipTrailTimer -= dt;
            if (shipTrailTimer <= 0.0f && Vector3Length(ship.velocity) > 18.0f) {
                shipTrailTimer = 0.022f;
                const Vector3 fwd = Vector3Normalize(ship.forward());
                const Vector3 baseLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwd));
                const Vector3 baseUp = Vector3CrossProduct(fwd, baseLeft);
                const float cb = std::cos(ship.bank);
                const float sb = std::sin(ship.bank);
                const Vector3 left = Vector3Add(Vector3Scale(baseLeft, cb), Vector3Scale(baseUp, sb));
                const Vector3 tail = Vector3Add(ship.position, Vector3Scale(fwd, -4.5f));
                shipTrail.push_back({
                    Vector3Add(tail, Vector3Scale(left, 6.2f)),
                    Vector3Add(tail, Vector3Scale(left, -6.2f)),
                    Vector3Add(ship.position, Vector3Scale(fwd, -5.0f)),
                });
                if (shipTrail.size() > 18) {
                    shipTrail.erase(shipTrail.begin());
                }
            } else if (Vector3Length(ship.velocity) <= 18.0f && !shipTrail.empty()) {
                shipTrail.erase(shipTrail.begin());
            }
        }
        cameraShake *= std::exp(-12.0f * dt);

        if (comboTimer > 0.0f && !cutscene.active) {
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
        if (overdriveTimer > 0.0f) {
            overdriveTimer = std::max(0.0f, overdriveTimer - dt);
        }
        if (scoreSurgeTimer > 0.0f) {
            scoreSurgeTimer = std::max(0.0f, scoreSurgeTimer - dt);
        }
        const int scoreMult = (scoreSurgeTimer > 0.0f) ? 2 : 1;

        // Fire twin wing-tip plasma bolts (Space or Left Mouse Button)
        if (!gameOver && !cutscene.active &&
            (IsKeyDown(KEY_SPACE) || IsMouseButtonDown(MOUSE_BUTTON_LEFT)) &&
            ship.fireCooldown <= 0.0f && chaseCamera) {
            const Vector3 fwd = ship.forward();
            const Vector3 right = Vector3Normalize(ship.right());
            const Vector3 aimPoint = Vector3Add(ship.position, Vector3Scale(fwd, 240.0f));
            const Vector3 shipTail = Vector3Add(ship.position, Vector3Scale(fwd, -3.0f));
            const float boltSpeed = (overdriveTimer > 0.0f) ? 680.0f : 560.0f;

            for (int side : {-1, 1}) {
                const Vector3 muzzle = Vector3Add(shipTail, Vector3Scale(right, static_cast<float>(side) * 5.6f));
                const Vector3 dir = Vector3Normalize(Vector3Subtract(aimPoint, muzzle));
                const Vector3 boltVel = Vector3Add(Vector3Scale(dir, boltSpeed), ship.velocity);
                bolts.push_back({toVec3(muzzle), toVec3(muzzle), toVec3(boltVel), 1.8f, 2.2f});
            }
            ship.fireCooldown = (overdriveTimer > 0.0f) ? 0.055f : 0.11f;
            ship.muzzleFlashTimer = 0.06f;
            cameraShake = std::max(cameraShake, 0.08f);
            sfx.playBlaster(fxRng);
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
            bool hitBoss = false;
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
                            hitBoss = false;
                        }
                    }
                }
                if (boss.active &&
                    segmentHitsSphere(bolt.prevPos, bolt.pos, boss.position, boss.radius + bolt.radius)) {
                    const float dSq = Vec3::distanceSq(bolt.prevPos, boss.position);
                    if (dSq < bestDistSq) {
                        bestDistSq = dSq;
                        hitBoss = true;
                        hitAlienIdx = -1;
                    }
                }
            }

            if (hitBoss) {
                boss.hp -= 1;
                boss.hitFlash = 0.14f;
                hitMarkerTimer = 0.16f;
                score += 25 * combo * scoreMult;
                const Vec3 hitPt = bolt.pos;
                spawnExplosionSparks(sparks, hitPt, fxRng, (boss.hp <= 0) ? 55 : 10);
                if (boss.hp <= 0) {
                    boss.active = false;
                    ++bossesDestroyed;
                    const int bossBonus = 2500 * wave * scoreMult;
                    score += bossBonus;
                    ship.shield = std::min(100.0f, ship.shield + 45.0f);
                    cameraShake = std::max(cameraShake, 1.0f);
                    shockRings.push_back({toRayVec(boss.position), {0.2f, 1.0f, 0.2f}, 20.0f, 10.0f, 110.0f, 0.65f, 0.65f, GOLD});
                    shockRings.push_back({toRayVec(boss.position), {0.9f, 0.3f, 0.1f}, 68.0f, 8.0f, 88.0f, 0.52f, 0.52f, {255, 70, 110, 255}});
                    bannerText = TextFormat("MOTHERSHIP DESTROYED! +%d  (+45%% SHIELD)", bossBonus);
                    bannerColor = GOLD;
                    bannerTimer = 2.6f;
                    sfx.playBossDestroy();
                } else {
                    shockRings.push_back({toRayVec(hitPt), {0.0f, 1.0f, 0.2f}, 30.0f, 3.0f, 18.0f, 0.20f, 0.20f, {255, 95, 130, 220}});
                    sfx.playHitTick(fxRng);
                    if (!boss.phaseTwoAlerted && boss.hp * 100 <= boss.maxHp * 65) {
                        boss.phaseTwoAlerted = true;
                        sfx.playBossAlert();
                    }
                }

                bolts[i] = bolts.back();
                bolts.pop_back();
                continue;
            }

            if (hitAlienIdx >= 0) {
                AlienShip& alien = aliens[static_cast<std::size_t>(hitAlienIdx)];
                alien.hp -= 1;
                alien.hitFlash = 0.18f;
                hitMarkerTimer = 0.16f;
                spawnExplosionSparks(sparks, alien.position, fxRng, alien.hp <= 0 ? 28 : 12);
                if (alien.hp <= 0) {
                    alien.alive = false;
                    score += 350 * combo * scoreMult;
                    combo = std::min(16, combo + 1);
                    comboTimer = 2.8f;
                    ++aliensDestroyed;
                    cameraShake = std::max(cameraShake, 0.45f);
                    shockRings.push_back({toRayVec(alien.position), {0.3f, 1.0f, 0.2f}, 25.0f, 4.0f, 36.0f, 0.42f, 0.42f, {255, 80, 170, 255}});
                    spawnPowerUp(powerUps, alien.position, fxRng, true);
                    sfx.playAlienDestroy(fxRng);
                } else {
                    shockRings.push_back({toRayVec(alien.position), {0.0f, 1.0f, 0.0f}, 0.0f, 3.0f, 16.0f, 0.22f, 0.22f, {120, 255, 195, 220}});
                    sfx.playHitTick(fxRng);
                }

                bolts[i] = bolts.back();
                bolts.pop_back();
                continue;
            }

            if (hitIdx >= 0) {
                Body& hitBody = scene.bodies[static_cast<std::size_t>(hitIdx)];
                spawnExplosionSparks(sparks, hitBody.position, fxRng, 14);
                shockRings.push_back({toRayVec(hitBody.position), {0.2f, 0.9f, 0.4f}, 45.0f, 2.5f, hitBody.radius * 4.5f + 10.0f, 0.30f, 0.30f, {255, 175, 75, 235}});
                spawnPowerUp(powerUps, hitBody.position, fxRng, false);
                sfx.playAsteroidPop(fxRng);
                respawnAsteroid(hitBody, static_cast<std::size_t>(hitIdx), scene, simCfg, distMode, fxRng);
                score += 100 * combo * scoreMult;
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

        // Update explosion sparks & expanding shockwave rings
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
        for (std::size_t i = 0; i < shockRings.size();) {
            ShockRing& sr = shockRings[i];
            sr.life -= dt;
            if (sr.life <= 0.0f) {
                shockRings[i] = shockRings.back();
                shockRings.pop_back();
            } else {
                const float p = 1.0f - (sr.life / sr.maxLife);
                sr.radius = 2.5f + (sr.maxRadius - 2.5f) * (1.0f - (1.0f - p) * (1.0f - p));
                ++i;
            }
        }
        for (std::size_t i = 0; i < shieldHitArcs.size();) {
            shieldHitArcs[i].timer -= dt;
            if (shieldHitArcs[i].timer <= 0.0f) {
                shieldHitArcs[i] = shieldHitArcs.back();
                shieldHitArcs.pop_back();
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
        Vec3 hitSourcePos = shipPos;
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
            if (dSq <= rSum * rSum && dSq > 1e-6f && !hitThisFrame && !cutscene.active) {
                const float d = std::sqrt(dSq);
                const Vec3 n = diff / d;
                ship.position = {
                    b.position.x + n.x * (rSum + 1.0f),
                    b.position.y + n.y * (rSum + 1.0f),
                    b.position.z + n.z * (rSum + 1.0f),
                };
                ship.velocity = {n.x * 65.0f, n.y * 65.0f, n.z * 65.0f};
                hitThisFrame = true;
                hitSourcePos = b.position;
            }
        }
        if (arcadeMode && boss.active && !hitThisFrame && !cutscene.active) {
            const float rSum = ship.radius + boss.radius;
            const Vec3 diff = shipPos - boss.position;
            const float dSq = diff.lengthSq();
            const float surfaceDist = std::max(0.0f, std::sqrt(dSq) - rSum);
            if (surfaceDist < nearestHazardDist) {
                nearestHazardDist = surfaceDist;
            }
            if (dSq <= rSum * rSum && dSq > 1e-6f) {
                const float d = std::sqrt(dSq);
                const Vec3 n = diff / d;
                ship.position = {
                    boss.position.x + n.x * (rSum + 2.0f),
                    boss.position.y + n.y * (rSum + 2.0f),
                    boss.position.z + n.z * (rSum + 2.0f),
                };
                ship.velocity = {n.x * 85.0f, n.y * 85.0f, n.z * 85.0f};
                hitThisFrame = true;
                hitSourcePos = boss.position;
            }
        }
        if (hitThisFrame && ship.impactTimer <= 0.0f) {
            ++ship.hullHits;
            ship.impactTimer = 0.35f;
            cameraShake = std::max(cameraShake, 0.75f);
            spawnExplosionSparks(sparks, shipPos, fxRng, 14);
            shockRings.push_back({ship.position, {0.2f, 1.0f, 0.3f}, 30.0f, 5.0f, 24.0f, 0.28f, 0.28f, {255, 80, 90, 235}});
            const Vec3 hitDiff = hitSourcePos - shipPos;
            const float hitLen = hitDiff.length();
            const Vec3 hitDir = (hitLen > 1e-4f) ? (hitDiff / hitLen) : toVec3(ship.forward());
            shieldHitArcs.push_back({hitDir, 0.55f, 0.55f, true});
            sfx.playShieldHit();
            if (arcadeMode && ship.invulnTimer <= 0.0f && !gameOver) {
                ship.shield = std::max(0.0f, ship.shield - 20.0f);
                ship.invulnTimer = 0.75f;
                if (ship.shield <= 0.0f) {
                    gameOver = true;
                    sfx.playGameOver();
                }
            }
        }

        // EMP / Repulsor Shockwave (X or Right Mouse Button) powered by active spatial query
        if (!gameOver && !cutscene.active && (IsKeyPressed(KEY_X) || IsMouseButtonPressed(MOUSE_BUTTON_RIGHT)) &&
            ship.empCooldown <= 0.0f) {
            ship.empCooldown = 5.5f;
            empWave.origin = ship.position;
            empWave.timer = empWave.duration;
            cameraShake = std::max(cameraShake, 0.55f);
            empWave.queriedBoxes.clear();
            sfx.playEmpPulse();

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
                            shockRings.push_back({toRayVec(alien.position), {0.3f, 1.0f, 0.2f}, 25.0f, 4.0f, 36.0f, 0.42f, 0.42f, {255, 80, 170, 255}});
                            score += 350 * combo * scoreMult;
                            combo = std::min(16, combo + 1);
                            comboTimer = 2.8f;
                            ++aliensDestroyed;
                            spawnPowerUp(powerUps, alien.position, fxRng, true);
                            sfx.playAlienDestroy(fxRng);
                        }
                    }
                }
                if (boss.active) {
                    const Vec3 away = boss.position - shipPos;
                    const float dSq = away.lengthSq();
                    const float effR = empWave.maxRadius + boss.radius * 0.5f;
                    if (dSq <= effR * effR && dSq > 1e-4f) {
                        const Vec3 dir = away / std::sqrt(dSq);
                        boss.velocity += dir * 70.0f;
                        boss.hp -= 6;
                        boss.hitFlash = 0.28f;
                        ++aliensShocked;
                        if (boss.hp <= 0) {
                            boss.active = false;
                            ++bossesDestroyed;
                            const int bossBonus = 2500 * wave * scoreMult;
                            score += bossBonus;
                            ship.shield = std::min(100.0f, ship.shield + 45.0f);
                            cameraShake = std::max(cameraShake, 1.0f);
                            shockRings.push_back({toRayVec(boss.position), {0.2f, 1.0f, 0.2f}, 20.0f, 10.0f, 110.0f, 0.65f, 0.65f, GOLD});
                            shockRings.push_back({toRayVec(boss.position), {0.9f, 0.3f, 0.1f}, 68.0f, 8.0f, 88.0f, 0.52f, 0.52f, {255, 70, 110, 255}});
                            sfx.playBossDestroy();
                        } else if (!boss.phaseTwoAlerted && boss.hp * 100 <= boss.maxHp * 65) {
                            boss.phaseTwoAlerted = true;
                            sfx.playBossAlert();
                        }
                    }
                }
            }
            if (repelled > 0 || aliensShocked > 0) {
                score += std::min(1500, repelled * 10 + aliensShocked * 150) * scoreMult;
                highScore = std::max(highScore, score);
            }

            captureQueryBoxes(empBox);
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
        if (arcadeMode && !paused && !gameOver && !cutscene.active) {
            const float alienMaxSpeed = std::min(155.0f, 92.0f + static_cast<float>(wave) * 6.0f);
            const float kClusterAvoidR = clusterHazardRadius(simCfg);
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

                // Each interceptor targets its own 3D flanking arc around the player, keeping
                // firing perimeters outside dense asteroid cluster cores.
                const Vec3 flankOffset{
                    std::cos(alien.orbitPhase) * alien.preferredDist,
                    std::sin(alien.orbitPhase * 1.6f) * (alien.preferredDist * 0.42f),
                    std::sin(alien.orbitPhase) * alien.preferredDist,
                };
                const Vec3 rawFlankTarget{
                    std::clamp(shipPos.x + flankOffset.x, simCfg.worldBounds.min.x + 40.0f, simCfg.worldBounds.max.x - 40.0f),
                    std::clamp(shipPos.y + flankOffset.y, simCfg.worldBounds.min.y + 40.0f, simCfg.worldBounds.max.y - 40.0f),
                    std::clamp(shipPos.z + flankOffset.z, simCfg.worldBounds.min.z + 40.0f, simCfg.worldBounds.max.z - 40.0f),
                };
                const Vec3 flankTarget = pushOutOfClusters(
                    rawFlankTarget,
                    {flankOffset.x, flankOffset.y, flankOffset.z},
                    scene,
                    simCfg.worldBounds,
                    kClusterAvoidR + 20.0f);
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

                // Cluster-field avoidance: skirt around dense asteroid hubs instead of diving inside
                desiredDir += computeClusterAvoidance(
                    alien.position, flankTarget, alien.strafeSign, scene, kClusterAvoidR);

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

                // Query ahead via active CSC 212 spatial index for early asteroid avoidance
                const float velLen = alien.velocity.length();
                const Vec3 velDir = (velLen > 1.0f) ? (alien.velocity / velLen) : dirToPlayer;
                const Vec3 queryCenter = alien.position + velDir * 22.0f;
                const Vec3 avoidExt{42.0f, 42.0f, 42.0f};
                queryActiveRegion(solver, {queryCenter - avoidExt, queryCenter + avoidExt},
                                  octree, grid32, grid64, scene.bodies, alienAvoidCandidates);
                for (uint32_t idx : alienAvoidCandidates) {
                    const Body& b = scene.bodies[idx];
                    const Vec3 away = alien.position - b.position;
                    const float safeR = alien.radius + b.radius + 20.0f;
                    const float bDistSq = away.lengthSq();
                    if (bDistSq < safeR * safeR && bDistSq > 1e-4f) {
                        const float bDist = std::sqrt(bDistSq);
                        const float urgency = (safeR - bDist) / safeR;
                        desiredDir += (away / bDist) * (1.2f + 2.4f * urgency);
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
                const float targetBank = std::clamp(-yawDiff * 1.4f + alien.strafeSign * 0.25f, -0.65f, 0.65f);
                alien.bank += (targetBank - alien.bank) * std::min(1.0f, 6.0f * dt);

                alien.trailTimer -= dt;
                if (alien.trailTimer <= 0.0f) {
                    alien.trailTimer = 0.035f;
                    const Vector3 aFwd = Vector3Normalize(alien.forward());
                    const Vector3 tailPt = Vector3Subtract(toRayVec(alien.position), Vector3Scale(aFwd, 6.5f));
                    if (alien.trailCount < static_cast<int>(alien.trail.size())) {
                        alien.trail[static_cast<std::size_t>(alien.trailCount++)] = tailPt;
                    } else {
                        for (std::size_t t = 1; t < alien.trail.size(); ++t) {
                            alien.trail[t - 1] = alien.trail[t];
                        }
                        alien.trail.back() = tailPt;
                    }
                }

                if (alien.fireCooldown <= 0.0f && dist <= 460.0f) {
                    const Vec3 alienFwd = toVec3(alien.forward());
                    if (Vec3::dot(alienFwd, dirToPlayer) > 0.55f) {
                        const Vec3 muzzle = alien.position + dirToPlayer * (alien.radius + 2.0f);
                        alienBolts.push_back({muzzle, muzzle, dirToPlayer * 310.0f, 2.4f, 2.0f});
                        alien.fireCooldown = alienFireDelay(fxRng);
                        sfx.playAlienLaser(dist);
                    }
                }
            }

            // Update Wave 5+ Alien Mothership Boss
            if (boss.active) {
                boss.hitFlash = std::max(0.0f, boss.hitFlash - dt);
                boss.fireCooldown = std::max(0.0f, boss.fireCooldown - dt);
                boss.volleyCooldown = std::max(0.0f, boss.volleyCooldown - dt);
                boss.summonCooldown = std::max(0.0f, boss.summonCooldown - dt);
                boss.orbitPhase += dt * 0.22f;

                const Vec3 flankOffset{
                    std::cos(boss.orbitPhase) * 265.0f,
                    std::sin(boss.orbitPhase * 1.4f) * 55.0f,
                    std::sin(boss.orbitPhase) * 265.0f,
                };
                const Vec3 rawTargetPos{
                    std::clamp(shipPos.x + flankOffset.x, simCfg.worldBounds.min.x + 80.0f, simCfg.worldBounds.max.x - 80.0f),
                    std::clamp(shipPos.y + flankOffset.y, simCfg.worldBounds.min.y + 80.0f, simCfg.worldBounds.max.y - 80.0f),
                    std::clamp(shipPos.z + flankOffset.z, simCfg.worldBounds.min.z + 80.0f, simCfg.worldBounds.max.z - 80.0f),
                };
                const Vec3 targetPos = pushOutOfClusters(
                    rawTargetPos,
                    {flankOffset.x, flankOffset.y, flankOffset.z},
                    scene,
                    simCfg.worldBounds,
                    kClusterAvoidR + boss.radius + 20.0f);
                const Vec3 toOrbit = targetPos - boss.position;
                const float orbitD = std::sqrt(toOrbit.lengthSq());
                const float bossSpeed = 48.0f + static_cast<float>(wave - 5) * 4.0f;
                const Vec3 clusterPush = computeClusterAvoidance(
                    boss.position, targetPos, 1.0f, scene, kClusterAvoidR + boss.radius * 0.4f);
                Vec3 steerDir = ((orbitD > 1e-3f) ? (toOrbit / orbitD) : Vec3{0.0f, 0.0f, 0.0f}) + clusterPush * 0.65f;
                const float steerLen = steerDir.length();
                if (steerLen > 1e-4f) {
                    steerDir = steerDir / steerLen;
                }
                const Vec3 desiredVel = steerDir * bossSpeed;
                boss.velocity += (desiredVel - boss.velocity) * std::min(1.0f, 2.0f * dt);
                boss.position += boss.velocity * dt;

                // Capital ship parts asteroids cleanly via active spatial query
                const Vec3 bossExt{boss.radius + 24.0f, boss.radius + 24.0f, boss.radius + 24.0f};
                queryActiveRegion(solver, {boss.position - bossExt, boss.position + bossExt},
                                  octree, grid32, grid64, scene.bodies, alienAvoidCandidates);
                for (uint32_t idx : alienAvoidCandidates) {
                    Body& b = scene.bodies[idx];
                    const Vec3 away = b.position - boss.position;
                    const float safeR = boss.radius + b.radius + 6.0f;
                    const float bDistSq = away.lengthSq();
                    if (bDistSq < safeR * safeR && bDistSq > 1e-4f) {
                        const Vec3 dir = away / std::sqrt(bDistSq);
                        b.velocity += dir * (95.0f * dt);
                    }
                }

                const Vec3 toPlayer = shipPos - boss.position;
                const float pDist = std::sqrt(std::max(toPlayer.lengthSq(), 1e-4f));
                const Vec3 dirToPlayer = toPlayer / pDist;
                const float targetYaw = std::atan2(dirToPlayer.x, dirToPlayer.z);
                const float yawDiff = std::atan2(std::sin(targetYaw - boss.yaw), std::cos(targetYaw - boss.yaw));
                boss.yaw += yawDiff * std::min(1.0f, 1.8f * dt);
                const float targetPitch = std::asin(std::clamp(dirToPlayer.y, -0.55f, 0.55f));
                boss.pitch += (targetPitch - boss.pitch) * std::min(1.0f, 1.6f * dt);
                boss.bank += (std::clamp(-yawDiff * 0.9f, -0.22f, 0.22f) - boss.bank) * std::min(1.0f, 3.0f * dt);

                const Vector3 bFwd = Vector3Normalize(boss.forward());
                const Vector3 bLeft = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, bFwd));

                if (boss.fireCooldown <= 0.0f && pDist <= 680.0f) {
                    for (int side : {-1, 1}) {
                        const Vector3 turretWorld = Vector3Add(
                            Vector3Add(toRayVec(boss.position), Vector3Scale(bFwd, 18.0f)),
                            Vector3Scale(bLeft, static_cast<float>(side) * 20.0f));
                        const Vec3 tPos = toVec3(turretWorld);
                        const Vec3 aimDiff = shipPos - tPos;
                        const float aimLen = std::sqrt(std::max(aimDiff.lengthSq(), 1e-4f));
                        const Vec3 aimDir = aimDiff / aimLen;
                        alienBolts.push_back({tPos, tPos, aimDir * 290.0f, 3.2f, 3.2f});
                    }
                    boss.fireCooldown = (boss.hp * 100 <= boss.maxHp * 65) ? 1.45f : 1.95f;
                    sfx.playAlienLaser(pDist);
                }

                // Phase II (< 65% HP): 5-bolt spread fan & occasional interceptor escort launch
                if (boss.hp * 100 <= boss.maxHp * 65 && boss.volleyCooldown <= 0.0f && pDist <= 720.0f) {
                    const Vec3 nose = boss.position + toVec3(bFwd) * 26.0f;
                    const Vec3 perp = toVec3(bLeft);
                    for (int s = -2; s <= 2; ++s) {
                        Vec3 spread = dirToPlayer + perp * (static_cast<float>(s) * 0.14f);
                        const float sl = std::sqrt(std::max(spread.lengthSq(), 1e-4f));
                        spread = spread / sl;
                        alienBolts.push_back({nose, nose, spread * 270.0f, 3.4f, 3.0f});
                    }
                    boss.volleyCooldown = 6.0f;
                    sfx.playAlienLaser(pDist * 0.7f);
                }
                if (boss.hp * 100 <= boss.maxHp * 65 && boss.summonCooldown <= 0.0f && activeAliens < 10) {
                    AlienShip escort;
                    escort.position = pushOutOfClusters(
                        boss.position + toVec3(bLeft) * 44.0f,
                        toVec3(bLeft),
                        scene,
                        simCfg.worldBounds,
                        kClusterAvoidR + 24.0f);
                    escort.radius = 7.5f;
                    escort.hp = 3;
                    escort.maxHp = 3;
                    escort.fireCooldown = 1.4f;
                    escort.strafeSign = (activeAliens % 2 == 0) ? 1.0f : -1.0f;
                    escort.orbitPhase = boss.orbitPhase + 1.5f;
                    escort.preferredDist = 145.0f;
                    escort.speedMult = 1.12f;
                    aliens.push_back(escort);
                    boss.summonCooldown = 10.5f;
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
                    cameraShake = std::max(cameraShake, 0.55f);
                    const float boltLen = ab.vel.length();
                    const Vec3 boltDir = (boltLen > 1e-4f) ? (ab.vel * (-1.0f / boltLen)) : toVec3(ship.forward());
                    shieldHitArcs.push_back({boltDir, 0.55f, 0.55f, ab.radius > 2.5f});
                    sfx.playShieldHit();
                    if (ship.invulnTimer <= 0.0f) {
                        const float dmg = (ab.radius > 2.5f) ? 16.0f : 12.0f;
                        ship.shield = std::max(0.0f, ship.shield - dmg);
                        ship.invulnTimer = 0.55f;
                        ship.impactTimer = 0.35f;
                        if (ship.shield <= 0.0f) {
                            gameOver = true;
                            sfx.playGameOver();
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
                    const int coreBonus = 500 * wave * scoreMult;
                    score += coreBonus;
                    ship.shield = std::min(100.0f, ship.shield + 20.0f);
                    spawnExplosionSparks(sparks, core.position, fxRng, 22);
                    shockRings.push_back({toRayVec(core.position), {0.1f, 1.0f, 0.1f}, 18.0f, core.radius, core.radius * 3.8f, 0.45f, 0.45f, GOLD});
                    bannerText = TextFormat("PLANET SALVAGED! +%d  (+20%% SHIELD)", coreBonus);
                    bannerColor = GOLD;
                    bannerTimer = 1.8f;
                    sfx.playPlanetSalvage();
                } else {
                    ++coresRemaining;
                }
            }

            if ((coresRemaining == 0 && !dataCores.empty()) || jumpToWave > 0) {
                if (boss.active && jumpToWave == 0) {
                    if (!boss.warnedWaveClear) {
                        boss.warnedWaveClear = true;
                        bannerText = "ALL PLANETS SALVAGED — DESTROY THE ALIEN MOTHERSHIP!";
                        bannerColor = {255, 95, 70, 255};
                        bannerTimer = 2.6f;
                    }
                } else {
                    const std::size_t prevPhase = phaseIndexForWave(wave);
                    const bool jumped = jumpToWave > 0;
                    wave = jumped ? jumpToWave : wave + 1;
                    jumpToWave = 0;
                    ship.shield = std::min(100.0f, ship.shield + 35.0f);
                    simCfg.bodyCount = std::min<std::size_t>(18000, 3000 + static_cast<std::size_t>(wave - 1) * 2500);
                    scene = generateScene(simCfg, distMode);
                    const int nextCores = std::min(10, 4 + wave);
                    spawnDataCores(dataCores, scene, simCfg, distMode, nextCores, fxRng);
                    alienBolts.clear();
                    missiles.clear();
                    spawnAlienSquadron(aliens, scene, simCfg, wave, score, fxRng);
                    spawnAlienBoss(boss, scene, simCfg, wave, ship, fxRng);
                    activeAliens = static_cast<int>(aliens.size());
                    coresRemaining = nextCores;
                    if (boss.active) {
                        bannerText = TextFormat("WAVE %d — WARNING: ALIEN MOTHERSHIP DETECTED!", wave);
                        bannerColor = {255, 85, 70, 255};
                        cameraShake = std::max(cameraShake, 0.5f);
                        sfx.playBossAlert();
                    } else if (wave >= 3 && !aliens.empty()) {
                        bannerText = TextFormat("WAVE %d — %zu ASTEROIDS  |  %zu ALIEN INTERCEPTORS INBOUND!",
                                                wave, simCfg.bodyCount, aliens.size());
                        bannerColor = {255, 110, 145, 255};
                        sfx.playWaveClear();
                    } else {
                        bannerText = TextFormat("WAVE %d — %zu ASTEROIDS IN SECTOR!", wave, simCfg.bodyCount);
                        bannerColor = {90, 245, 255, 255};
                        sfx.playWaveClear();
                    }
                    bannerTimer = 3.0f;

                    // A new phase opens with its fleet dropping out of hyperspace.
                    const std::size_t newPhase = phaseIndexForWave(wave);
                    if ((jumped || newPhase != prevPhase) && kPhases[newPhase].fleetSize > 0) {
                        bolts.clear();
                        shipTrail.clear();
                        startFleetCutscene(cutscene, newPhase, ship, scene, simCfg, aliens, boss);
                    }
                }
            }
        }
        // Update & magnetically collect Power-Up Drops
        for (std::size_t i = 0; i < powerUps.size();) {
            PowerUp& pu = powerUps[i];
            pu.life -= dt;
            pu.spin += dt * 3.2f;
            if (pu.life <= 0.0f) {
                powerUps[i] = powerUps.back();
                powerUps.pop_back();
                continue;
            }
            const Vec3 toShip = shipPos - pu.position;
            const float dSq = toShip.lengthSq();
            if (dSq < 70.0f * 70.0f && dSq > 1e-4f) {
                const float d = std::sqrt(dSq);
                pu.velocity += (toShip / d) * (360.0f * dt);
            }
            pu.velocity = pu.velocity * std::exp(-2.2f * dt);
            pu.position += pu.velocity * dt;

            const float pickupR = ship.radius + pu.radius + 4.5f;
            if (!gameOver && dSq <= pickupR * pickupR) {
                const Color pCol = powerUpColor(pu.kind);
                spawnExplosionSparks(sparks, pu.position, fxRng, 18);
                shockRings.push_back({toRayVec(pu.position), {0.0f, 1.0f, 0.2f}, 20.0f, 3.0f, 24.0f, 0.36f, 0.36f, pCol});
                sfx.playPowerupPickup();
                if (pu.kind == PowerUpKind::Overdrive) {
                    overdriveTimer = 8.0f;
                    bannerText = "OVERDRIVE — 2X BLASTER FIRE RATE (8s)!";
                } else if (pu.kind == PowerUpKind::EmpReset) {
                    ship.empCooldown = 0.0f;
                    ship.shield = std::min(100.0f, ship.shield + 15.0f);
                    bannerText = "EMP RECHARGED + 15% SHIELD!";
                } else {
                    scoreSurgeTimer = 10.0f;
                    bannerText = "2X SCORE SURGE ACTIVE (10s)!";
                }
                bannerColor = pCol;
                bannerTimer = 1.9f;
                powerUps[i] = powerUps.back();
                powerUps.pop_back();
                continue;
            }
            ++i;
        }

        // Multi-Lock Homing Micro-Missiles scan & salvo launch ([T] or Middle Mouse Button)
        missileTargets.clear();
        if (chaseCamera && !gameOver && !cutscene.active) {
            constexpr std::size_t kMaxMissileLocks = 6;
            const Vec3 fwd = toVec3(ship.forward());

            if (arcadeMode && boss.active) {
                const Vec3 toBoss = boss.position - shipPos;
                const float along = Vec3::dot(toBoss, fwd);
                if (along > 25.0f && along < 580.0f) {
                    const float perpSq = std::max(0.0f, toBoss.lengthSq() - along * along);
                    if (perpSq <= (along * 0.45f) * (along * 0.45f)) {
                        missileTargets.push_back({MissileTargetKind::Boss, 0, boss.position});
                    }
                }
            }

            if (arcadeMode) {
                struct ScoredAlien {
                    std::size_t idx;
                    float along;
                };
                std::vector<ScoredAlien> coneAliens;
                for (std::size_t aIdx = 0; aIdx < aliens.size(); ++aIdx) {
                    if (!aliens[aIdx].alive) {
                        continue;
                    }
                    const Vec3 toA = aliens[aIdx].position - shipPos;
                    const float along = Vec3::dot(toA, fwd);
                    if (along < 20.0f || along > 480.0f) {
                        continue;
                    }
                    const float perpSq = std::max(0.0f, toA.lengthSq() - along * along);
                    if (perpSq <= (along * 0.42f) * (along * 0.42f)) {
                        coneAliens.push_back({aIdx, along});
                    }
                }
                std::sort(coneAliens.begin(), coneAliens.end(), [](const ScoredAlien& a, const ScoredAlien& b) {
                    return a.along < b.along;
                });
                for (const ScoredAlien& sa : coneAliens) {
                    if (missileTargets.size() >= kMaxMissileLocks) {
                        break;
                    }
                    missileTargets.push_back({MissileTargetKind::Alien, sa.idx, aliens[sa.idx].position});
                }
            }

            if (missileTargets.size() < kMaxMissileLocks) {
                const Vec3 mCenter = shipPos + fwd * 210.0f;
                const Vec3 mExt{170.0f, 170.0f, 170.0f};
                queryActiveRegion(solver, {mCenter - mExt, mCenter + mExt},
                                  octree, grid32, grid64, scene.bodies, missileCandidates);

                struct ScoredRock {
                    uint32_t idx;
                    float score;
                };
                std::vector<ScoredRock> coneRocks;
                for (uint32_t idx : missileCandidates) {
                    const Vec3 toR = scene.bodies[idx].position - shipPos;
                    const float along = Vec3::dot(toR, fwd);
                    if (along < 24.0f || along > 380.0f) {
                        continue;
                    }
                    const float perpSq = std::max(0.0f, toR.lengthSq() - along * along);
                    const float maxCone = along * 0.34f;
                    if (perpSq <= maxCone * maxCone) {
                        coneRocks.push_back({idx, along + std::sqrt(perpSq) * 1.4f});
                    }
                }
                std::sort(coneRocks.begin(), coneRocks.end(), [](const ScoredRock& a, const ScoredRock& b) {
                    return a.score < b.score;
                });
                for (const ScoredRock& sr : coneRocks) {
                    if (missileTargets.size() >= kMaxMissileLocks) {
                        break;
                    }
                    missileTargets.push_back({MissileTargetKind::Asteroid, sr.idx, scene.bodies[sr.idx].position});
                }
            }

            if ((IsKeyPressed(KEY_T) || IsMouseButtonPressed(MOUSE_BUTTON_MIDDLE)) &&
                ship.missileCooldown <= 0.0f && !missileTargets.empty()) {
                ship.missileCooldown = 3.5f;
                const Vector3 fwdRay = Vector3Normalize(ship.forward());
                const Vector3 leftRay = Vector3Normalize(Vector3CrossProduct({0.0f, 1.0f, 0.0f}, fwdRay));
                const Vector3 upRay = Vector3CrossProduct(fwdRay, leftRay);

                const std::size_t salvoCount = (missileTargets.size() == 1 &&
                                                missileTargets[0].kind == MissileTargetKind::Boss)
                                                   ? 4
                                                   : std::min<std::size_t>(kMaxMissileLocks, missileTargets.size());
                for (std::size_t m = 0; m < salvoCount; ++m) {
                    const MissileTarget& tgt = missileTargets[m % missileTargets.size()];
                    const float sideSign = (m % 2 == 0) ? -1.0f : 1.0f;
                    const float spreadLat = (1.0f + static_cast<float>(m / 2) * 0.45f) * sideSign;
                    const Vector3 launchPos = Vector3Add(
                        ship.position,
                        Vector3Add(Vector3Scale(leftRay, sideSign * 6.5f), Vector3Scale(upRay, -1.5f)));
                    const Vector3 launchDir = Vector3Normalize(
                        Vector3Add(Vector3Scale(fwdRay, 0.85f),
                                   Vector3Add(Vector3Scale(leftRay, spreadLat * 0.35f),
                                              Vector3Scale(upRay, 0.22f))));
                    const Vec3 initVel = toVec3(Vector3Add(Vector3Scale(launchDir, 330.0f),
                                                           Vector3Scale(ship.velocity, 0.5f)));
                    HomingMissile hm;
                    hm.prevPos = toVec3(launchPos);
                    hm.pos = hm.prevPos;
                    hm.vel = initVel;
                    hm.targetKind = tgt.kind;
                    hm.targetIdx = tgt.index;
                    missiles.push_back(hm);
                }
                cameraShake = std::max(cameraShake, 0.22f);
                sfx.playMissileLaunch();
            }
        }

        // Advance & home active micro-missiles
        for (std::size_t i = 0; i < missiles.size();) {
            HomingMissile& hm = missiles[i];
            hm.prevPos = hm.pos;
            hm.life -= dt;
            hm.launchCoast = std::max(0.0f, hm.launchCoast - dt);
            if (hm.life <= 0.0f || !simCfg.worldBounds.containsPoint(hm.pos)) {
                missiles[i] = missiles.back();
                missiles.pop_back();
                continue;
            }

            Vec3 desiredPos = hm.pos + hm.vel;
            float hitTargetRadius = 4.0f;
            bool targetValid = false;
            if (hm.targetKind == MissileTargetKind::Boss && arcadeMode && boss.active) {
                desiredPos = boss.position;
                hitTargetRadius = boss.radius + 3.0f;
                targetValid = true;
            } else if (hm.targetKind == MissileTargetKind::Alien && arcadeMode &&
                       hm.targetIdx < aliens.size() && aliens[hm.targetIdx].alive) {
                desiredPos = aliens[hm.targetIdx].position;
                hitTargetRadius = aliens[hm.targetIdx].radius + 3.5f;
                targetValid = true;
            } else if (hm.targetKind == MissileTargetKind::Asteroid &&
                       hm.targetIdx < scene.bodies.size()) {
                desiredPos = scene.bodies[hm.targetIdx].position;
                hitTargetRadius = scene.bodies[hm.targetIdx].radius + 3.5f;
                targetValid = true;
            }

            if (targetValid && hm.launchCoast <= 0.0f) {
                const Vec3 toTgt = desiredPos - hm.pos;
                const float d = std::sqrt(std::max(toTgt.lengthSq(), 1e-4f));
                const Vec3 desiredVel = (toTgt / d) * 440.0f;
                hm.vel += (desiredVel - hm.vel) * std::min(1.0f, 7.5f * dt);
                const float vLen = std::sqrt(std::max(hm.vel.lengthSq(), 1e-4f));
                hm.vel = (hm.vel / vLen) * 440.0f;
            }
            hm.pos += hm.vel * dt;

            hm.trailTimer -= dt;
            if (hm.trailTimer <= 0.0f) {
                hm.trailTimer = 0.025f;
                if (hm.trailCount < static_cast<int>(hm.trail.size())) {
                    hm.trail[static_cast<std::size_t>(hm.trailCount++)] = toRayVec(hm.pos);
                } else {
                    for (std::size_t t = 1; t < hm.trail.size(); ++t) {
                        hm.trail[t - 1] = hm.trail[t];
                    }
                    hm.trail.back() = toRayVec(hm.pos);
                }
            }

            bool detonated = false;
            if (targetValid && segmentHitsSphere(hm.prevPos, hm.pos, desiredPos, hitTargetRadius)) {
                detonated = true;
                if (hm.targetKind == MissileTargetKind::Boss) {
                    boss.hp -= 3;
                    boss.hitFlash = 0.22f;
                    hitMarkerTimer = 0.18f;
                    score += 75 * combo * scoreMult;
                    spawnExplosionSparks(sparks, hm.pos, fxRng, (boss.hp <= 0) ? 55 : 18);
                    if (boss.hp <= 0) {
                        boss.active = false;
                        ++bossesDestroyed;
                        const int bossBonus = 2500 * wave * scoreMult;
                        score += bossBonus;
                        ship.shield = std::min(100.0f, ship.shield + 45.0f);
                        cameraShake = std::max(cameraShake, 1.0f);
                        shockRings.push_back({toRayVec(boss.position), {0.2f, 1.0f, 0.2f}, 20.0f, 10.0f, 110.0f, 0.65f, 0.65f, GOLD});
                        bannerText = TextFormat("MOTHERSHIP DESTROYED! +%d  (+45%% SHIELD)", bossBonus);
                        bannerColor = GOLD;
                        bannerTimer = 2.6f;
                        sfx.playBossDestroy();
                    } else {
                        shockRings.push_back({toRayVec(hm.pos), {0.0f, 1.0f, 0.2f}, 30.0f, 4.0f, 26.0f, 0.26f, 0.26f, {255, 165, 65, 235}});
                        sfx.playHitTick(fxRng);
                        if (!boss.phaseTwoAlerted && boss.hp * 100 <= boss.maxHp * 65) {
                            boss.phaseTwoAlerted = true;
                            sfx.playBossAlert();
                        }
                    }
                } else if (hm.targetKind == MissileTargetKind::Alien) {
                    AlienShip& alien = aliens[hm.targetIdx];
                    alien.hp -= 2;
                    alien.hitFlash = 0.24f;
                    hitMarkerTimer = 0.18f;
                    spawnExplosionSparks(sparks, alien.position, fxRng, alien.hp <= 0 ? 28 : 16);
                    if (alien.hp <= 0) {
                        alien.alive = false;
                        score += 350 * combo * scoreMult;
                        combo = std::min(16, combo + 1);
                        comboTimer = 2.8f;
                        ++aliensDestroyed;
                        cameraShake = std::max(cameraShake, 0.45f);
                        shockRings.push_back({toRayVec(alien.position), {0.3f, 1.0f, 0.2f}, 25.0f, 4.0f, 38.0f, 0.42f, 0.42f, {255, 80, 170, 255}});
                        spawnPowerUp(powerUps, alien.position, fxRng, true);
                        sfx.playAlienDestroy(fxRng);
                    } else {
                        shockRings.push_back({toRayVec(alien.position), {0.0f, 1.0f, 0.0f}, 0.0f, 3.0f, 20.0f, 0.24f, 0.24f, {255, 195, 70, 235}});
                        sfx.playHitTick(fxRng);
                    }
                } else {
                    Body& hitBody = scene.bodies[hm.targetIdx];
                    spawnExplosionSparks(sparks, hitBody.position, fxRng, 18);
                    shockRings.push_back({toRayVec(hitBody.position), {0.2f, 0.9f, 0.4f}, 45.0f, 3.0f, hitBody.radius * 5.0f + 14.0f, 0.34f, 0.34f, {255, 190, 70, 240}});
                    spawnPowerUp(powerUps, hitBody.position, fxRng, false);
                    sfx.playAsteroidPop(fxRng);
                    respawnAsteroid(hitBody, hm.targetIdx, scene, simCfg, distMode, fxRng);
                    score += 150 * combo * scoreMult;
                    combo = std::min(16, combo + 1);
                    comboTimer = 2.5f;
                    hitMarkerTimer = 0.16f;
                    ++destroyedCount;
                }
            }

            if (detonated) {
                missiles[i] = missiles.back();
                missiles.pop_back();
                continue;
            }
            ++i;
        }

        highScore = std::max(highScore, score);

        if (cutscene.active && !paused) {
            cutscene.t += dt;

            // The arrival's gravity wave clears asteroids from the jump zone with the active
            // spatial index, and flashes the octants / cells that the query visited.
            if (!cutscene.pulseDone && cutscene.t >= FleetCutscene::kPulseAt) {
                cutscene.pulseDone = true;
                const Vec3 center = toVec3(cutscene.anchor);
                constexpr float kR = FleetCutscene::kPulseRadius;
                const AABB zone{center - Vec3{kR, kR, kR}, center + Vec3{kR, kR, kR}};
                queryActiveRegion(solver, zone, octree, grid32, grid64, scene.bodies, empCandidates);
                for (uint32_t idx : empCandidates) {
                    Body& b = scene.bodies[idx];
                    const Vec3 away = b.position - center;
                    const float d = away.length();
                    if (d < kR && d > 1e-3f) {
                        cutscene.pushedRocks.push_back({idx, b.velocity});
                        b.velocity += (away / d) * (170.0f * (1.0f - d / kR) + 40.0f);
                    }
                }
                empWave.origin = cutscene.anchor;
                empWave.timer = empWave.duration;
                captureQueryBoxes(zone);
                sfx.playEmpPulse();
            }

            // Nothing damps velocity in Uniform mode, so give each rock its original speed back
            // once it has left the zone; otherwise the sector would stay permanently faster.
            const bool ending = cutscene.t >= cutscene.endAt || (cutscene.t > 0.3f && IsKeyPressed(KEY_ENTER));
            for (std::size_t i = 0; i < cutscene.pushedRocks.size();) {
                const auto [idx, oldVel] = cutscene.pushedRocks[i];
                const bool valid = idx < scene.bodies.size();
                if (!valid || ending ||
                    Vec3::distanceSq(scene.bodies[idx].position, toVec3(cutscene.anchor)) >
                        FleetCutscene::kPulseRadius * FleetCutscene::kPulseRadius) {
                    if (valid) {
                        scene.bodies[idx].velocity = oldVel;
                    }
                    cutscene.pushedRocks[i] = cutscene.pushedRocks.back();
                    cutscene.pushedRocks.pop_back();
                } else {
                    ++i;
                }
            }

            // Turn the player's ship to face the threat so control returns looking at the fleet.
            const Vector3 toFleet = Vector3Normalize(Vector3Subtract(cutscene.anchor, ship.position));
            const float ease = 1.0f - std::exp(-2.5f * dt);
            const float targetYaw = std::atan2(toFleet.x, toFleet.z);
            ship.yaw += std::atan2(std::sin(targetYaw - ship.yaw), std::cos(targetYaw - ship.yaw)) * ease;
            ship.pitch += (std::asin(std::clamp(toFleet.y, -0.9f, 0.9f)) - ship.pitch) * ease;
            ship.bank += (0.0f - ship.bank) * ease;

            updateFleetCutscene(cutscene, boss, shockRings, cameraShake);
            const bool skip = cutscene.t > 0.3f && IsKeyPressed(KEY_ENTER);
            if (skip || cutscene.t >= cutscene.endAt) {
                finishFleetCutscene(cutscene, aliens, boss, ship);
                if (skip) {
                    ship.yaw = targetYaw;
                    snapCamera = true;
                }
                bannerTimer = 3.0f;
                skipMouseFrames = 2;
            }
        }

        // Forward target lock query (180 units ahead of ship)
        int lockedIdx = -1;
        if (chaseCamera && !cutscene.active) {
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

        if (cutscene.active) {
            applyCutsceneCamera(cutscene, ship, camera);
        }

        if (cameraShake > 0.004f && (chaseCamera || cutscene.active)) {
            const Vector3 shakeOffset{
                std::sin(animTime * 71.0f) * cameraShake * 1.4f,
                std::cos(animTime * 89.0f) * cameraShake * 1.1f,
                std::sin(animTime * 53.0f) * cameraShake * 1.2f,
            };
            camera.position = Vector3Add(camera.position, shakeOffset);
            camera.target = Vector3Add(camera.target, Vector3Scale(shakeOffset, 0.45f));
        }

        // Render
        BeginDrawing();
        ClearBackground({9, 13, 24, 255});

        // Fog: denser in the close chase view, much thinner in the far sector-orbit view.
        const float fogDensity = (chaseCamera || cutscene.active) ? (1.0f / 1150.0f) : (1.0f / 3400.0f);
        SetShaderValue(instShader, instViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(instShader, instFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(shipShader, shipViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(shipShader, shipFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(planetShader, planetViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(planetShader, planetFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(planetShader, planetTimeLoc, &animTime, SHADER_UNIFORM_FLOAT);
        SetShaderValue(ringShader, ringViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(ringShader, ringFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(ringShader, ringTimeLoc, &animTime, SHADER_UNIFORM_FLOAT);
        SetShaderValue(bossHullShader, bossHullViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(bossHullShader, bossHullFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(bossGlowShader, bossGlowViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(bossGlowShader, bossGlowFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(bossGlowShader, bossGlowTimeLoc, &animTime, SHADER_UNIFORM_FLOAT);
        SetShaderValue(alienShader, alienViewPosLoc, &camera.position, SHADER_UNIFORM_VEC3);
        SetShaderValue(alienShader, alienFogDensityLoc, &fogDensity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(alienShader, alienTimeLoc, &animTime, SHADER_UNIFORM_FLOAT);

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

        // Draw 3D space-dust velocity streaks around the camera for speed perception
        if (chaseCamera) {
            constexpr float kBoxHalf = 140.0f;
            constexpr float kBoxSpan = kBoxHalf * 2.0f;
            const float shipSpd = Vector3Length(ship.velocity);
            const float streakTime = std::clamp(0.015f + (shipSpd / 280.0f) * 0.035f, 0.015f, 0.055f);
            const Vector3 velDir = (shipSpd > 8.0f) ? ship.velocity : Vector3Scale(ship.forward(), 18.0f);
            const Vector3 streakVec = Vector3Scale(velDir, streakTime);
            for (const Vector3& baseMote : dustMotes) {
                auto wrapCoord = [](float val, float center, float span, float half) {
                    float d = std::fmod(val - center, span);
                    if (d > half) d -= span;
                    if (d < -half) d += span;
                    return center + d;
                };
                const Vector3 p{
                    wrapCoord(baseMote.x, camera.position.x, kBoxSpan, kBoxHalf),
                    wrapCoord(baseMote.y, camera.position.y, kBoxSpan, kBoxHalf),
                    wrapCoord(baseMote.z, camera.position.z, kBoxSpan, kBoxHalf),
                };
                const float dist = Vector3Distance(p, camera.position);
                if (dist < 14.0f) {
                    continue;
                }
                const float edgeFade = 1.0f - std::clamp(dist / (kBoxHalf * 1.35f), 0.0f, 1.0f);
                const unsigned char alpha = static_cast<unsigned char>((70.0f + std::min(shipSpd, 220.0f) * 0.65f) * edgeFade);
                const Color streakCol = (shiftHeld && IsKeyDown(KEY_W))
                                            ? Color{150, 235, 255, alpha}
                                            : Color{185, 210, 240, alpha};
                DrawLine3D(p, Vector3Subtract(p, streakVec), streakCol);
            }
        }

        // Draw additive-glowing plasma bolts, missiles, power-ups, ship trails, sparks & shockwave rings
        if (!bolts.empty() || !missiles.empty() || !powerUps.empty() || !sparks.empty() || !shockRings.empty() || shipTrail.size() > 1) {
            beginGlow();
            for (std::size_t t = 1; t < shipTrail.size(); ++t) {
                const float frac = static_cast<float>(t) / static_cast<float>(shipTrail.size() - 1);
                const unsigned char wingA = static_cast<unsigned char>(95.0f * frac * frac);
                const unsigned char engA = static_cast<unsigned char>(165.0f * frac * frac);
                DrawLine3D(shipTrail[t - 1].leftWing, shipTrail[t].leftWing, {120, 220, 255, wingA});
                DrawLine3D(shipTrail[t - 1].rightWing, shipTrail[t].rightWing, {120, 220, 255, wingA});
                DrawCylinderEx(shipTrail[t - 1].engine, shipTrail[t].engine,
                               0.25f + 0.85f * frac, 0.35f + 1.05f * frac, 5, {95, 215, 255, engA});
            }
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
            for (const ShockRing& sr : shockRings) {
                const float alpha = std::clamp(sr.life / sr.maxLife, 0.0f, 1.0f);
                Color c = sr.color;
                c.a = static_cast<unsigned char>(alpha * 225.0f);
                DrawCircle3D(sr.pos, sr.radius, sr.axis, sr.angleDeg, c);
                DrawBillboard(camera, glowTex, sr.pos, sr.radius * 0.85f,
                              {c.r, c.g, c.b, static_cast<unsigned char>(alpha * 110.0f)});
            }
            for (const HomingMissile& hm : missiles) {
                for (int t = 1; t < hm.trailCount; ++t) {
                    const float frac = static_cast<float>(t) / static_cast<float>(hm.trailCount);
                    const unsigned char ta = static_cast<unsigned char>(190.0f * frac);
                    DrawLine3D(hm.trail[static_cast<std::size_t>(t - 1)],
                               hm.trail[static_cast<std::size_t>(t)], {255, 165, 65, ta});
                }
                const Vector3 tail = toRayVec(hm.prevPos);
                const Vector3 head = toRayVec(hm.pos);
                DrawCylinderEx(tail, head, 1.35f, 0.45f, 6, {255, 185, 65, 240});
                DrawBillboard(camera, glowTex, head, 11.5f, {255, 200, 90, 235});
            }
            for (const PowerUp& pu : powerUps) {
                const Vector3 pPos = toRayVec(pu.position);
                const Color pCol = powerUpColor(pu.kind);
                const float pulse = 0.85f + 0.15f * std::sin(animTime * 7.0f + pu.spin);
                DrawBillboard(camera, glowTex, pPos, 22.0f * pulse, {pCol.r, pCol.g, pCol.b, 155});
                DrawCircle3D(pPos, pu.radius * 1.35f, {0.4f, 1.0f, 0.2f}, pu.spin * RAD2DEG, pCol);
            }
            endGlow();
        }
        for (const PowerUp& pu : powerUps) {
            const Vector3 pPos = toRayVec(pu.position);
            const Color pCol = powerUpColor(pu.kind);
            DrawSphereWires(pPos, pu.radius * 0.72f, 4, 4, pCol);
            DrawSphere(pPos, pu.radius * 0.42f, WHITE);
        }

        drawShipModel(ship, &omenModel, hasOmenModel, camera, glowTex, animTime);

        // Draw Salvage Planets & Enemy Alien Ships + Bolts in Arcade Mode
        if (arcadeMode) {
            for (const DataCore& core : dataCores) {
                if (core.collected) {
                    continue;
                }
                const Vector3 cPos = toRayVec(core.position);
                const std::size_t typeIdx = static_cast<std::size_t>(std::clamp(core.planetType, 0, 2));
                const Vector3 rimCol = (typeIdx == 0)
                                           ? Vector3{0.35f, 0.78f, 1.00f}
                                           : ((typeIdx == 1) ? Vector3{1.00f, 0.72f, 0.35f}
                                                             : Vector3{0.55f, 0.92f, 1.00f});
                SetShaderValue(planetShader, planetRimColorLoc, &rimCol, SHADER_UNIFORM_VEC3);

                const Matrix planetXform = MatrixMultiply(
                    MatrixMultiply(MatrixScale(core.radius, core.radius, core.radius),
                                   MatrixRotateXYZ({0.18f, core.spin * 0.48f, 0.12f})),
                    MatrixTranslate(cPos.x, cPos.y, cPos.z));
                DrawMesh(planetMesh, planetMats[typeIdx], planetXform);

                if (core.hasRing) {
                    ringMat.maps[MATERIAL_MAP_DIFFUSE].color =
                        (typeIdx == 1) ? Color{235, 200, 145, 205} : Color{155, 230, 255, 195};
                    const Matrix ringXform = MatrixMultiply(
                        MatrixMultiply(MatrixScale(core.radius, core.radius, core.radius),
                                       MatrixRotateXYZ({0.42f, core.spin * 0.25f, -0.28f})),
                        MatrixTranslate(cPos.x, cPos.y, cPos.z));
                    rlDisableBackfaceCulling();
                    DrawMesh(planetRingMesh, ringMat, ringXform);
                    rlEnableBackfaceCulling();
                }

                const Color haloCol = (typeIdx == 0)
                                          ? Color{110, 210, 255, 115}
                                          : ((typeIdx == 1) ? Color{255, 195, 100, 120}
                                                            : Color{150, 240, 255, 120});
                beginGlow();
                DrawBillboard(camera, glowTex, cPos, core.radius * 3.0f, haloCol);
                endGlow();
            }

            if (cutscene.active) {
                drawCutsceneFleet(cutscene, boss, &alienModel, hasAlienModel, isAlienUfoGlb,
                                  &bossModel, hasBossModel, camera, glowTex, animTime);
            }
            for (const AlienShip& alien : aliens) {
                if (alien.alive && !cutscene.active) {
                    drawAlienShipModel(alien, &alienModel, hasAlienModel, isAlienUfoGlb, camera, glowTex, animTime);
                }
            }

            if (boss.active && !cutscene.active) {
                drawAlienBossModel(boss, &bossModel, hasBossModel, camera, glowTex, animTime);
            }

            if (!alienBolts.empty()) {
                beginGlow();
                for (const AlienBolt& ab : alienBolts) {
                    const Vector3 tail = toRayVec(ab.prevPos);
                    const Vector3 head = toRayVec(ab.pos);
                    const bool isHeavy = (ab.radius > 2.5f);
                    DrawCylinderEx(tail, head, isHeavy ? 2.85f : 1.65f, isHeavy ? 2.85f : 1.65f, 6,
                                   isHeavy ? Color{255, 80, 35, 210} : Color{255, 50, 110, 195});
                    DrawCylinderEx(tail, head, isHeavy ? 1.25f : 0.70f, isHeavy ? 1.25f : 0.70f, 6,
                                   isHeavy ? Color{255, 235, 190, 255} : Color{255, 205, 225, 255});
                    DrawBillboard(camera, glowTex, head, isHeavy ? 16.5f : 9.5f,
                                  isHeavy ? Color{255, 110, 45, 240} : Color{255, 65, 125, 225});
                }
                endGlow();
            }
        }

        // Draw EMP shockwave & queried spatial boxes
        if (empWave.timer > 0.0f) {
            const float progress = 1.0f - (empWave.timer / empWave.duration);
            const float curR = 12.0f + progress * empWave.maxRadius;
            const unsigned char alpha = static_cast<unsigned char>((1.0f - progress) * 230.0f);
            DrawSphereWires(empWave.origin, curR, 8, 12, {90, 255, 225, alpha});
            beginGlow();
            DrawBillboard(camera, glowTex, empWave.origin, curR * 1.1f, {70, 220, 255, static_cast<unsigned char>(alpha / 2)});
            endGlow();
            for (const AABB& box : empWave.queriedBoxes) {
                drawWireBox(box, {90, 255, 225, static_cast<unsigned char>(alpha * 0.7f)});
            }
        }

        if (lockedIdx >= 0) {
            drawWireBox(scene.bodies[static_cast<std::size_t>(lockedIdx)].bounds(), {90, 255, 170, 230});
        }

        if (showWireframes && !cutscene.active) {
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

        if (cutscene.active) {
            drawCutsceneOverlay(cutscene, w, h);
        } else {
            // Tactical 2D Cockpit HUD
            if (chaseCamera) {
                drawAttitudeAndReticle(ship, camera, scene.bodies, collidingFlags, lockedIdx, hitMarkerTimer);
                if (!gameOver) {
                    drawMultiLockDiamonds(missileTargets, powerUps, ship, camera, ship.missileCooldown <= 0.01f, w, h);
                }
            }
            if (arcadeMode) {
                drawCoreWaypoints(ship, camera, dataCores, aliens, boss, w, h);
                if (chaseCamera && !gameOver) {
                    drawOffscreenIndicators(ship, camera, dataCores, aliens, boss, animTime, w, h);
                }
            }
            if (!gameOver) {
                drawShieldHitArcs(shieldHitArcs, camera, w, h);
            }

            drawCompassTape(ship, scene, distMode, w, chaseCamera, paused,
                            arcadeMode, wave, coresRemaining, static_cast<int>(dataCores.size()));
            if (arcadeMode) {
                drawBossHealthBar(boss, w, chaseCamera && !paused);
            }
            drawCombatPanel(w, score, highScore, destroyedCount, activeAliens, combo, comboTimer,
                            ship.fireCooldown, ship.empCooldown, ship.missileCooldown,
                            missileTargets.size(), overdriveTimer, scoreSurgeTimer, bolts.size());
            drawProximityRadar(ship, scene, dataCores, aliens, boss, powerUps, arcadeMode, distMode,
                               shipNearby, collidingFlags, lockedIdx, w, h);

            if (!compactHud) {
                drawSolverPanel(solver, distMode, simCfg.bodyCount, buildMs, queryMs, stats, pairs.size(),
                                chaseCamera, showWireframes, highlightCollisions, paused, !sfx.muted);
                drawShipTelemetryPanel(ship, simCfg.worldBounds, nearestHazardDist, boosting,
                                       arcadeMode, activeSkin, h);
                drawControlsBar(w, h);
            } else {
                drawHudFrame(16, 16, 210, 32, solverColor(solver), 185);
                hudText(TextFormat("FPS %d  |  [C] Full HUD", GetFPS()), 26, 24, 15, LIGHTGRAY);
            }

            if (bannerTimer > 0.0f && !gameOver) {
                const int bw = hudMeasure(bannerText.c_str(), 18);
                const int bossOffset = (arcadeMode && boss.active) ? 46 : 0;
                const int by = (chaseCamera ? 124 : 144) + bossOffset;
                drawHudFrame(w / 2 - bw / 2 - 18, by - 8, bw + 36, 34, bannerColor, 215);
                hudText(bannerText.c_str(), w / 2 - bw / 2, by, 18, bannerColor);
            }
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
            hudText(TextFormat("Asteroids Blasted: %d   |   Aliens: %d   |   Motherships: %d",
                                destroyedCount, aliensDestroyed, bossesDestroyed),
                     mx + 34, my + 144, 17, RAYWHITE);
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
    releaseMaterial(skyMat);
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
    if (hasBossModel) {
        UnloadModel(bossModel);
    } else {
        UnloadShader(bossHullShader);
        UnloadShader(bossGlowShader);
    }
    if (hasAlienModel) {
        UnloadModel(alienModel);
    } else {
        UnloadShader(alienShader);
    }
    if (alienSkinTex.id != 0) {
        UnloadTexture(alienSkinTex);
    }
    for (Material& pm : planetMats) {
        releaseMaterial(pm);
    }
    for (Texture2D& tex : planetTextures) {
        if (tex.id != 0) {
            UnloadTexture(tex);
        }
    }
    releaseMaterial(ringMat);
    UnloadMesh(planetRingMesh);
    UnloadMesh(planetMesh);
    UnloadShader(planetShader);
    UnloadShader(ringShader);
    if (hasOmenModel) {
        UnloadModel(omenModel);
    }
    for (Texture2D& tex : shipSkinTextures) {
        if (tex.id != 0) {
            UnloadTexture(tex);
        }
    }
    UnloadShader(shipShader);
    releaseMaterial(normalMat);
    releaseMaterial(collideMat);
    UnloadShader(instShader);
    sfx.shutdown();
    if (IsAudioDeviceReady()) {
        CloseAudioDevice();
    }
    CloseWindow();
    return 0;
}
