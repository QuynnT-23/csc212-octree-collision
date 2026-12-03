#include "uniform_grid.hpp"

#include <algorithm>
#include <cmath>

namespace octcol {

namespace {

Vec3 clampPoint(const Vec3& p, const AABB& bounds) {
    return {
        std::clamp(p.x, bounds.min.x, bounds.max.x),
        std::clamp(p.y, bounds.min.y, bounds.max.y),
        std::clamp(p.z, bounds.min.z, bounds.max.z),
    };
}

}  // namespace

UniformGrid3D::UniformGrid3D(const AABB& worldBounds, UniformGridConfig config)
    : worldBounds_(worldBounds), config_(config) {
    if (config_.resolution == 0) {
        config_.resolution = 1;
    }
    const Vec3 worldSize = worldBounds_.size();
    const float r = static_cast<float>(config_.resolution);
    cellSize_ = {worldSize.x / r, worldSize.y / r, worldSize.z / r};
    invCellSize_ = {
        cellSize_.x > 0.0f ? 1.0f / cellSize_.x : 0.0f,
        cellSize_.y > 0.0f ? 1.0f / cellSize_.y : 0.0f,
        cellSize_.z > 0.0f ? 1.0f / cellSize_.z : 0.0f,
    };

    const std::size_t totalCells =
        config_.resolution * config_.resolution * config_.resolution;
    cells_.resize(totalCells);
}

void UniformGrid3D::clear() {
    for (std::size_t idx : activeCellIndices_) {
        cells_[idx].clear();
    }
    activeCellIndices_.clear();
    overflowIndices_.clear();
}

void UniformGrid3D::pointToCell(const Vec3& p,
                                std::size_t& ix,
                                std::size_t& iy,
                                std::size_t& iz) const {
    const int maxIdx = static_cast<int>(config_.resolution) - 1;
    const int gx = static_cast<int>(std::floor((p.x - worldBounds_.min.x) * invCellSize_.x));
    const int gy = static_cast<int>(std::floor((p.y - worldBounds_.min.y) * invCellSize_.y));
    const int gz = static_cast<int>(std::floor((p.z - worldBounds_.min.z) * invCellSize_.z));

    ix = static_cast<std::size_t>(std::clamp(gx, 0, maxIdx));
    iy = static_cast<std::size_t>(std::clamp(gy, 0, maxIdx));
    iz = static_cast<std::size_t>(std::clamp(gz, 0, maxIdx));
}

void UniformGrid3D::rebuild(const std::vector<Body>& bodies) {
    clear();

    for (uint32_t bodyIdx = 0; bodyIdx < static_cast<uint32_t>(bodies.size()); ++bodyIdx) {
        const AABB box = bodies[bodyIdx].bounds();
        if (!worldBounds_.intersects(box)) {
            overflowIndices_.push_back(bodyIdx);
            continue;
        }

        const Vec3 minClamped = clampPoint(box.min, worldBounds_);
        const Vec3 maxClamped = clampPoint(box.max, worldBounds_);

        std::size_t minX, minY, minZ;
        std::size_t maxX, maxY, maxZ;
        pointToCell(minClamped, minX, minY, minZ);
        pointToCell(maxClamped, maxX, maxY, maxZ);

        for (std::size_t iz = minZ; iz <= maxZ; ++iz) {
            for (std::size_t iy = minY; iy <= maxY; ++iy) {
                for (std::size_t ix = minX; ix <= maxX; ++ix) {
                    const std::size_t cIdx = cellIndex(ix, iy, iz);
                    if (cells_[cIdx].empty()) {
                        activeCellIndices_.push_back(cIdx);
                    }
                    cells_[cIdx].push_back(bodyIdx);
                }
            }
        }
    }
}

void UniformGrid3D::detectCollisions(const std::vector<Body>& bodies,
                                     std::vector<CollisionPair>& outPairs,
                                     BroadPhaseStats* outStats) const {
    outPairs.clear();
    std::size_t checks = 0;

    for (std::size_t cIdx : activeCellIndices_) {
        const auto& list = cells_[cIdx];
        const std::size_t count = list.size();
        if (count < 2) {
            continue;
        }

        for (std::size_t i = 0; i < count; ++i) {
            const uint32_t idxA = list[i];
            const Body& a = bodies[idxA];
            const AABB boxA = a.bounds();

            for (std::size_t j = i + 1; j < count; ++j) {
                const uint32_t idxB = list[j];
                const Body& b = bodies[idxB];
                const AABB boxB = b.bounds();

                if (!boxA.intersects(boxB)) {
                    continue;
                }

                const Vec3 overlapMin = clampPoint(
                    {
                        std::max(boxA.min.x, boxB.min.x),
                        std::max(boxA.min.y, boxB.min.y),
                        std::max(boxA.min.z, boxB.min.z),
                    },
                    worldBounds_);

                std::size_t ox, oy, oz;
                pointToCell(overlapMin, ox, oy, oz);
                if (cellIndex(ox, oy, oz) != cIdx) {
                    continue;
                }

                ++checks;
                if (spheresCollide(a, b)) {
                    outPairs.emplace_back(a.id, b.id);
                }
            }
        }
    }

    if (!overflowIndices_.empty()) {
        std::vector<uint8_t> inOverflow(bodies.size(), 0);
        for (uint32_t idx : overflowIndices_) {
            inOverflow[idx] = 1;
        }
        for (uint32_t idxA : overflowIndices_) {
            const Body& a = bodies[idxA];
            for (uint32_t idxB = 0; idxB < static_cast<uint32_t>(bodies.size()); ++idxB) {
                if (idxA == idxB || (inOverflow[idxB] && idxB < idxA)) {
                    continue;
                }
                ++checks;
                if (spheresCollide(a, bodies[idxB])) {
                    outPairs.emplace_back(a.id, bodies[idxB].id);
                }
            }
        }
    }

    if (outStats != nullptr) {
        *outStats = computeStats(checks);
    }
}

void UniformGrid3D::queryAABB(const AABB& region,
                              const std::vector<Body>& bodies,
                              std::vector<uint32_t>& outBodyIndices) const {
    outBodyIndices.clear();
    if (bodies.empty()) {
        return;
    }

    std::vector<uint8_t> visited(bodies.size(), 0);
    if (worldBounds_.intersects(region)) {
        const Vec3 minClamped = clampPoint(region.min, worldBounds_);
        const Vec3 maxClamped = clampPoint(region.max, worldBounds_);

        std::size_t minX, minY, minZ;
        std::size_t maxX, maxY, maxZ;
        pointToCell(minClamped, minX, minY, minZ);
        pointToCell(maxClamped, maxX, maxY, maxZ);

        for (std::size_t iz = minZ; iz <= maxZ; ++iz) {
            for (std::size_t iy = minY; iy <= maxY; ++iy) {
                for (std::size_t ix = minX; ix <= maxX; ++ix) {
                    const auto& cell = cells_[cellIndex(ix, iy, iz)];
                    for (uint32_t idx : cell) {
                        if (!visited[idx] && bodies[idx].bounds().intersects(region)) {
                            visited[idx] = 1;
                            outBodyIndices.push_back(idx);
                        }
                    }
                }
            }
        }
    }

    for (uint32_t idx : overflowIndices_) {
        if (!visited[idx] && bodies[idx].bounds().intersects(region)) {
            visited[idx] = 1;
            outBodyIndices.push_back(idx);
        }
    }
}

BroadPhaseStats UniformGrid3D::computeStats(std::size_t candidateChecks) const {
    BroadPhaseStats stats;
    stats.structureUnits = cells_.size();
    stats.activeUnits = activeCellIndices_.size();
    stats.candidateChecks = candidateChecks;

    std::size_t entryBytes = overflowIndices_.size() * sizeof(uint32_t) +
                             activeCellIndices_.size() * sizeof(std::size_t);
    for (std::size_t cIdx : activeCellIndices_) {
        entryBytes += cells_[cIdx].size() * sizeof(uint32_t);
    }

    stats.memoryBytes = cells_.size() * sizeof(std::vector<uint32_t>) + entryBytes;
    return stats;
}

}  // namespace octcol
