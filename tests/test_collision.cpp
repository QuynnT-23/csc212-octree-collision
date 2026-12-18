#include "brute_force.hpp"
#include "math3d.hpp"
#include "octree.hpp"
#include "simulation.hpp"
#include "uniform_grid.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using namespace octcol;

namespace {

std::vector<CollisionPair> sortedCopy(std::vector<CollisionPair> pairs) {
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

void assertParity(const AABB& world,
                  const std::vector<Body>& bodies,
                  OctreeConfig octCfg = {},
                  UniformGridConfig gridCfg = {}) {
    std::vector<CollisionPair> expected;
    BruteForceDetector::detectCollisions(bodies, expected);
    expected = sortedCopy(std::move(expected));

    Octree octree(world, octCfg);
    octree.rebuild(bodies);
    std::vector<CollisionPair> octPairs;
    BroadPhaseStats octStats;
    octree.detectCollisions(bodies, octPairs, &octStats);

    // Ensure no duplicate pairs were emitted.
    auto octSorted = sortedCopy(octPairs);
    assert(std::adjacent_find(octSorted.begin(), octSorted.end()) == octSorted.end());
    assert(octSorted == expected);

    UniformGrid3D grid(world, gridCfg);
    grid.rebuild(bodies);
    std::vector<CollisionPair> gridPairs;
    BroadPhaseStats gridStats;
    grid.detectCollisions(bodies, gridPairs, &gridStats);

    auto gridSorted = sortedCopy(gridPairs);
    assert(std::adjacent_find(gridSorted.begin(), gridSorted.end()) == gridSorted.end());
    assert(gridSorted == expected);
}

void testEmptyAndSingleBody() {
    const AABB world{{-50.0f, -50.0f, -50.0f}, {50.0f, 50.0f, 50.0f}};
    assertParity(world, {});

    std::vector<Body> one{{0, {0.0f, 0.0f, 0.0f}, {}, 2.0f}};
    assertParity(world, one);
}

void testExactBoundaryAndOriginMidplanes() {
    const AABB world{{-100.0f, -100.0f, -100.0f}, {100.0f, 100.0f, 100.0f}};
    std::vector<Body> bodies = {
        {0, {0.0f, 0.0f, 0.0f}, {}, 1.5f},       // Straddles all 8 octants at origin
        {1, {2.0f, 0.0f, 0.0f}, {}, 1.0f},       // Touches body 0
        {2, {-2.5f, 0.0f, 0.0f}, {}, 1.0f},      // Exact tangency with body 0 (dist = 2.5 <= 2.5)
        {3, {100.0f, 100.0f, 100.0f}, {}, 2.0f}, // On world max corner
        {4, {98.5f, 99.0f, 99.0f}, {}, 1.0f},    // Overlaps body 3 near max corner
        {5, {-100.0f, -100.0f, -100.0f}, {}, 2.0f},
        {6, {-103.0f, -100.0f, -100.0f}, {}, 1.5f}, // Completely outside world, touches body 5
        {7, {-110.0f, -110.0f, -110.0f}, {}, 1.0f}, // Completely outside world
        {8, {-111.0f, -110.0f, -110.0f}, {}, 1.0f}, // Outside world, overlaps body 7
    };
    assertParity(world, bodies, {2, 5}, {8});
    assertParity(world, bodies, {1, 6}, {32});
}

void testMaxDepthCoincidentCluster() {
    const AABB world{{-50.0f, -50.0f, -50.0f}, {50.0f, 50.0f, 50.0f}};
    // 40 bodies packed at the exact same spot: must terminate at maxDepth and find all N*(N-1)/2 pairs.
    std::vector<Body> bodies;
    for (uint32_t i = 0; i < 40; ++i) {
        bodies.push_back({i, {12.5f, -7.25f, 3.0f}, {}, 0.5f});
    }
    assertParity(world, bodies, {4, 5}, {16});
}

void testRandomizedUniformAndClustered() {
    const AABB world{{-100.0f, -100.0f, -100.0f}, {100.0f, 100.0f, 100.0f}};
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> posDist(-105.0f, 105.0f);
    std::uniform_real_distribution<float> radDist(0.5f, 5.0f);
    std::normal_distribution<float> clusterOffset(0.0f, 6.0f);

    for (int trial = 0; trial < 20; ++trial) {
        std::vector<Body> uniformBodies;
        for (uint32_t i = 0; i < 250; ++i) {
            uniformBodies.push_back({i, {posDist(rng), posDist(rng), posDist(rng)}, {}, radDist(rng)});
        }
        assertParity(world, uniformBodies, {6, 5}, {16});

        // Clustered trial around 3 hubs
        const Vec3 hubs[3] = {{-40.0f, 20.0f, -10.0f}, {35.0f, -30.0f, 25.0f}, {0.0f, 0.0f, 0.0f}};
        std::vector<Body> clusteredBodies;
        for (uint32_t i = 0; i < 250; ++i) {
            const Vec3& h = hubs[i % 3];
            clusteredBodies.push_back({
                i,
                {h.x + clusterOffset(rng), h.y + clusterOffset(rng), h.z + clusterOffset(rng)},
                {},
                radDist(rng),
            });
        }
        assertParity(world, clusteredBodies, {6, 6}, {24});
    }
}

void testOctreeQueryAABB() {
    const AABB world{{-100.0f, -100.0f, -100.0f}, {100.0f, 100.0f, 100.0f}};
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> posDist(-95.0f, 95.0f);
    std::uniform_real_distribution<float> radDist(0.5f, 4.0f);

    std::vector<Body> bodies;
    for (uint32_t i = 0; i < 300; ++i) {
        bodies.push_back({i, {posDist(rng), posDist(rng), posDist(rng)}, {}, radDist(rng)});
    }

    Octree octree(world, {6, 5});
    octree.rebuild(bodies);

    UniformGrid3D grid(world, {16});
    grid.rebuild(bodies);

    const AABB region{{-20.0f, -15.0f, -10.0f}, {25.0f, 30.0f, 15.0f}};
    std::vector<uint32_t> gotOct;
    octree.queryAABB(region, bodies, gotOct);
    std::sort(gotOct.begin(), gotOct.end());

    std::vector<uint32_t> gotGrid;
    grid.queryAABB(region, bodies, gotGrid);
    std::sort(gotGrid.begin(), gotGrid.end());

    std::vector<uint32_t> expected;
    for (uint32_t i = 0; i < static_cast<uint32_t>(bodies.size()); ++i) {
        if (bodies[i].bounds().intersects(region)) {
            expected.push_back(i);
        }
    }
    assert(gotOct == expected);
    assert(gotGrid == expected);
}

void testMixedSimulationParity() {
    SimulationConfig cfg;
    cfg.worldBounds = {{-250.0f, -250.0f, -250.0f}, {250.0f, 250.0f, 250.0f}};
    cfg.bodyCount = 600;
    cfg.clusterStdDev = 14.0f;
    cfg.mixedClusterFraction = 0.65f;

    SimulationScene scene = generateScene(cfg, DistributionMode::Mixed);
    assert(scene.bodies.size() == 600);
    assert(scene.clusterHubs.size() == cfg.clusterCount);
    assert(scene.clusteredBodyCount == 390);

    for (int f = 0; f < 30; ++f) {
        stepSimulation(scene, cfg, 1.0f / 60.0f);
    }
    assertParity(cfg.worldBounds, scene.bodies, {16, 7}, {32});
}

}  // namespace

int main() {
    testEmptyAndSingleBody();
    testExactBoundaryAndOriginMidplanes();
    testMaxDepthCoincidentCluster();
    testRandomizedUniformAndClustered();
    testOctreeQueryAABB();
    testMixedSimulationParity();

    std::cout << "All collision parity and spatial query tests passed!\n";
    return 0;
}
