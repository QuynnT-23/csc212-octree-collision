#pragma once

#include "math3d.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace octcol {

struct OctreeConfig {
    std::size_t maxObjectsPerNode = 16;
    std::size_t maxDepth = 7;
};

struct OctreeNode {
    AABB bounds;
    std::array<int32_t, 8> children{-1, -1, -1, -1, -1, -1, -1, -1};
    int32_t firstEntry = -1;
    uint32_t entryCount = 0;
    uint32_t depth = 0;

    bool isLeaf() const { return children[0] == -1; }
};

struct OctreeEntry {
    uint32_t bodyIdx = 0;
    int32_t next = -1;
};

class Octree {
public:
    Octree(const AABB& worldBounds, OctreeConfig config = {});

    void rebuild(const std::vector<Body>& bodies);
    void clear();

    void detectCollisions(const std::vector<Body>& bodies,
                          std::vector<CollisionPair>& outPairs,
                          BroadPhaseStats* outStats = nullptr) const;

    void queryAABB(const AABB& region,
                   const std::vector<Body>& bodies,
                   std::vector<uint32_t>& outBodyIndices) const;

    const AABB& worldBounds() const { return worldBounds_; }
    const OctreeConfig& config() const { return config_; }
    const std::vector<OctreeNode>& nodes() const { return nodes_; }

    BroadPhaseStats computeStats(std::size_t candidateChecks = 0) const;

private:
    AABB worldBounds_;
    OctreeConfig config_;
    std::vector<OctreeNode> nodes_;
    std::vector<OctreeEntry> entries_;
    std::vector<uint32_t> overflowIndices_;
    mutable std::vector<uint32_t> leafScratch_;

    void addEntry(int32_t nodeIdx, uint32_t bodyIdx);
    void insertIntoNode(int32_t nodeIdx,
                        uint32_t bodyIdx,
                        const AABB& bodyBounds,
                        const std::vector<Body>& bodies);
    void subdivideNode(int32_t nodeIdx, const std::vector<Body>& bodies);
    void queryNode(int32_t nodeIdx,
                   const AABB& region,
                   const std::vector<Body>& bodies,
                   std::vector<uint32_t>& outBodyIndices,
                   std::vector<uint8_t>& visited) const;
    bool leafOwnsPoint(const AABB& leafBounds, const Vec3& p) const;
};

}  // namespace octcol
