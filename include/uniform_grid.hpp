#pragma once

#include "math3d.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace octcol {

struct UniformGridConfig {
    std::size_t resolution = 32;  // R cells per axis -> R^3 total cells
};

class UniformGrid3D {
public:
    UniformGrid3D(const AABB& worldBounds, UniformGridConfig config = {});

    void rebuild(const std::vector<Body>& bodies);
    void clear();

    void detectCollisions(const std::vector<Body>& bodies,
                          std::vector<CollisionPair>& outPairs,
                          BroadPhaseStats* outStats = nullptr) const;

    void queryAABB(const AABB& region,
                   const std::vector<Body>& bodies,
                   std::vector<uint32_t>& outBodyIndices) const;

    const AABB& worldBounds() const { return worldBounds_; }
    const UniformGridConfig& config() const { return config_; }

    BroadPhaseStats computeStats(std::size_t candidateChecks = 0) const;

private:
    AABB worldBounds_;
    UniformGridConfig config_;
    Vec3 cellSize_;
    Vec3 invCellSize_;
    std::vector<std::vector<uint32_t>> cells_;
    std::vector<std::size_t> activeCellIndices_;
    std::vector<uint32_t> overflowIndices_;

    std::size_t cellIndex(std::size_t ix, std::size_t iy, std::size_t iz) const {
        const std::size_t r = config_.resolution;
        return (iz * r + iy) * r + ix;
    }

    void pointToCell(const Vec3& p, std::size_t& ix, std::size_t& iy, std::size_t& iz) const;
};

}  // namespace octcol
