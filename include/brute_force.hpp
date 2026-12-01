#pragma once

#include "math3d.hpp"

#include <cstddef>
#include <vector>

namespace octcol {

class BruteForceDetector {
public:
    static void detectCollisions(const std::vector<Body>& bodies,
                                 std::vector<CollisionPair>& outPairs,
                                 BroadPhaseStats* outStats = nullptr) {
        outPairs.clear();
        const std::size_t n = bodies.size();
        std::size_t checks = 0;

        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < n; ++j) {
                ++checks;
                if (spheresCollide(bodies[i], bodies[j])) {
                    outPairs.emplace_back(bodies[i].id, bodies[j].id);
                }
            }
        }

        if (outStats != nullptr) {
            outStats->memoryBytes = 0;
            outStats->structureUnits = 0;
            outStats->activeUnits = 0;
            outStats->candidateChecks = checks;
            outStats->maxDepthReached = 0;
        }
    }
};

}  // namespace octcol
