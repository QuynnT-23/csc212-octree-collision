#include "simulation.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace octcol {

namespace {

Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

void bounceWithinWorld(Body& b, const AABB& worldBounds) {
    const float minX = worldBounds.min.x + b.radius;
    const float maxX = worldBounds.max.x - b.radius;
    const float minY = worldBounds.min.y + b.radius;
    const float maxY = worldBounds.max.y - b.radius;
    const float minZ = worldBounds.min.z + b.radius;
    const float maxZ = worldBounds.max.z - b.radius;

    if (b.position.x < minX) {
        b.position.x = minX;
        b.velocity.x = -b.velocity.x;
    } else if (b.position.x > maxX) {
        b.position.x = maxX;
        b.velocity.x = -b.velocity.x;
    }

    if (b.position.y < minY) {
        b.position.y = minY;
        b.velocity.y = -b.velocity.y;
    } else if (b.position.y > maxY) {
        b.position.y = maxY;
        b.velocity.y = -b.velocity.y;
    }

    if (b.position.z < minZ) {
        b.position.z = minZ;
        b.velocity.z = -b.velocity.z;
    } else if (b.position.z > maxZ) {
        b.position.z = maxZ;
        b.velocity.z = -b.velocity.z;
    }
}

}  // namespace

SimulationScene generateScene(const SimulationConfig& cfg, DistributionMode mode) {
    SimulationScene scene;
    scene.bodies.reserve(cfg.bodyCount);

    std::mt19937 rng(cfg.seed);
    const Vec3 minB = cfg.worldBounds.min;
    const Vec3 maxB = cfg.worldBounds.max;
    const Vec3 margin{cfg.maxRadius, cfg.maxRadius, cfg.maxRadius};

    std::uniform_real_distribution<float> distX(minB.x + margin.x, maxB.x - margin.x);
    std::uniform_real_distribution<float> distY(minB.y + margin.y, maxB.y - margin.y);
    std::uniform_real_distribution<float> distZ(minB.z + margin.z, maxB.z - margin.z);
    std::uniform_real_distribution<float> distR(cfg.minRadius, cfg.maxRadius);
    std::uniform_real_distribution<float> distV(-cfg.maxSpeed, cfg.maxSpeed);
    std::uniform_real_distribution<float> orbitJitter(0.85f, 1.15f);

    if (mode == DistributionMode::Clustered || mode == DistributionMode::Mixed) {
        const std::size_t hubCount = std::max<std::size_t>(1, cfg.clusterCount);
        scene.clusterHubs.reserve(hubCount);
        const float hubPad = cfg.clusterStdDev * 3.0f + cfg.maxRadius;
        const Vec3 hubMargin{hubPad, hubPad, hubPad};
        std::uniform_real_distribution<float> hx(
            std::min(minB.x + hubMargin.x, 0.0f), std::max(maxB.x - hubMargin.x, 0.0f));
        std::uniform_real_distribution<float> hy(
            std::min(minB.y + hubMargin.y, 0.0f), std::max(maxB.y - hubMargin.y, 0.0f));
        std::uniform_real_distribution<float> hz(
            std::min(minB.z + hubMargin.z, 0.0f), std::max(maxB.z - hubMargin.z, 0.0f));
        for (std::size_t h = 0; h < hubCount; ++h) {
            scene.clusterHubs.push_back({hx(rng), hy(rng), hz(rng)});
        }
        if (mode == DistributionMode::Clustered) {
            scene.clusteredBodyCount = cfg.bodyCount;
        } else {
            const float clampedFrac = std::clamp(cfg.mixedClusterFraction, 0.0f, 1.0f);
            scene.clusteredBodyCount = std::min(
                cfg.bodyCount,
                static_cast<std::size_t>(std::llround(static_cast<double>(cfg.bodyCount) * clampedFrac)));
        }
    }

    std::normal_distribution<float> clusterOffset(0.0f, cfg.clusterStdDev);
    const float omega = std::sqrt(std::max(0.0f, cfg.clusterOrbitStiffness));

    for (uint32_t i = 0; i < static_cast<uint32_t>(cfg.bodyCount); ++i) {
        const float r = distR(rng);
        Vec3 pos;
        Vec3 vel;

        if (i >= scene.clusteredBodyCount || scene.clusterHubs.empty()) {
            pos = {distX(rng), distY(rng), distZ(rng)};
            vel = {distV(rng), distV(rng), distV(rng)};
        } else {
            const Vec3& hub = scene.clusterHubs[i % scene.clusterHubs.size()];
            Vec3 offset{clusterOffset(rng), clusterOffset(rng), clusterOffset(rng)};
            float offsetLen = offset.length();
            if (offsetLen < 4.0f) {
                offset = {4.0f, 0.0f, 0.0f};
                offsetLen = 4.0f;
            }

            pos = {
                std::clamp(hub.x + offset.x, minB.x + r, maxB.x - r),
                std::clamp(hub.y + offset.y, minB.y + r, maxB.y - r),
                std::clamp(hub.z + offset.z, minB.z + r, maxB.z - r),
            };

            const Vec3 axis = (std::abs(offset.y) < 0.9f * offsetLen)
                                  ? Vec3{0.0f, 1.0f, 0.0f}
                                  : Vec3{1.0f, 0.0f, 0.0f};
            Vec3 tangent = cross(offset, axis);
            const float tanLen = tangent.length();
            if (tanLen > 1e-4f) {
                tangent = tangent / tanLen;
            } else {
                tangent = {0.0f, 0.0f, 1.0f};
            }

            const float speed = omega * offsetLen * orbitJitter(rng);
            vel = tangent * speed;
        }

        scene.bodies.push_back({i, pos, vel, r});
    }

    return scene;
}

std::vector<Body> generateBodies(const SimulationConfig& cfg, DistributionMode mode) {
    return generateScene(cfg, mode).bodies;
}

void stepSimulation(std::vector<Body>& bodies, const AABB& worldBounds, float dt) {
    for (Body& b : bodies) {
        b.position += b.velocity * dt;
        bounceWithinWorld(b, worldBounds);
    }
}

void stepSimulation(SimulationScene& scene, const SimulationConfig& cfg, float dt) {
    if (scene.clusterHubs.empty() || scene.clusteredBodyCount == 0) {
        stepSimulation(scene.bodies, cfg.worldBounds, dt);
        return;
    }

    const std::size_t hubCount = scene.clusterHubs.size();
    const std::size_t clusteredLimit = std::min(scene.clusteredBodyCount, scene.bodies.size());
    const float k = cfg.clusterOrbitStiffness;

    for (std::size_t i = 0; i < scene.bodies.size(); ++i) {
        Body& b = scene.bodies[i];
        if (i < clusteredLimit) {
            const Vec3& hub = scene.clusterHubs[i % hubCount];
            // Symplectic Euler harmonic orbital pull keeps clusters swirling steadily.
            const Vec3 toHub = hub - b.position;
            b.velocity += toHub * (k * dt);
        }
        b.position += b.velocity * dt;
        bounceWithinWorld(b, cfg.worldBounds);
    }
}

}  // namespace octcol
