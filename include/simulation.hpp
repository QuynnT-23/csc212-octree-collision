#pragma once

#include "math3d.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace octcol {

enum class DistributionMode {
    Uniform,
    Clustered,
    Mixed,
};

struct SimulationConfig {
    AABB worldBounds{{-1000.0f, -1000.0f, -1000.0f}, {1000.0f, 1000.0f, 1000.0f}};
    std::size_t bodyCount = 1000;
    float minRadius = 1.0f;
    float maxRadius = 3.0f;
    float maxSpeed = 25.0f;
    std::size_t clusterCount = 4;
    float clusterStdDev = 24.0f;
    float clusterOrbitStiffness = 0.8f;
    float mixedClusterFraction = 0.65f;
    uint32_t seed = 212;
};

struct SimulationScene {
    std::vector<Body> bodies;
    std::vector<Vec3> clusterHubs;
    std::size_t clusteredBodyCount = 0;
};

SimulationScene generateScene(const SimulationConfig& cfg, DistributionMode mode);

std::vector<Body> generateBodies(const SimulationConfig& cfg, DistributionMode mode);

void stepSimulation(std::vector<Body>& bodies, const AABB& worldBounds, float dt);

void stepSimulation(SimulationScene& scene, const SimulationConfig& cfg, float dt);

}  // namespace octcol
