#include "octree.hpp"

#include <algorithm>

namespace octcol {

namespace {

AABB makeOctantBounds(const AABB& parent, const Vec3& center, int octant) {
    AABB child;
    child.min.x = (octant & 1) ? center.x : parent.min.x;
    child.max.x = (octant & 1) ? parent.max.x : center.x;

    child.min.y = (octant & 2) ? center.y : parent.min.y;
    child.max.y = (octant & 2) ? parent.max.y : center.y;

    child.min.z = (octant & 4) ? center.z : parent.min.z;
    child.max.z = (octant & 4) ? parent.max.z : center.z;
    return child;
}

Vec3 clampPoint(const Vec3& p, const AABB& bounds) {
    return {
        std::clamp(p.x, bounds.min.x, bounds.max.x),
        std::clamp(p.y, bounds.min.y, bounds.max.y),
        std::clamp(p.z, bounds.min.z, bounds.max.z),
    };
}

}  // namespace

Octree::Octree(const AABB& worldBounds, OctreeConfig config)
    : worldBounds_(worldBounds), config_(config) {
    clear();
}

void Octree::clear() {
    nodes_.clear();
    entries_.clear();
    overflowIndices_.clear();
    OctreeNode root;
    root.bounds = worldBounds_;
    root.depth = 0;
    nodes_.push_back(root);
}

void Octree::addEntry(int32_t nodeIdx, uint32_t bodyIdx) {
    const int32_t entryIdx = static_cast<int32_t>(entries_.size());
    entries_.push_back({bodyIdx, nodes_[nodeIdx].firstEntry});
    nodes_[nodeIdx].firstEntry = entryIdx;
    ++nodes_[nodeIdx].entryCount;
}

void Octree::rebuild(const std::vector<Body>& bodies) {
    clear();
    nodes_.reserve(std::max<std::size_t>(1, bodies.size() / 2));
    entries_.reserve(bodies.size() * 2);

    for (uint32_t i = 0; i < static_cast<uint32_t>(bodies.size()); ++i) {
        const AABB box = bodies[i].bounds();
        if (!worldBounds_.intersects(box)) {
            overflowIndices_.push_back(i);
            continue;
        }
        insertIntoNode(0, i, box, bodies);
    }
}

void Octree::insertIntoNode(int32_t nodeIdx,
                            uint32_t bodyIdx,
                            const AABB& bodyBounds,
                            const std::vector<Body>& bodies) {
    if (nodes_[nodeIdx].isLeaf()) {
        addEntry(nodeIdx, bodyIdx);
        if (nodes_[nodeIdx].entryCount > config_.maxObjectsPerNode &&
            nodes_[nodeIdx].depth < config_.maxDepth) {
            subdivideNode(nodeIdx, bodies);
        }
        return;
    }

    for (int octant = 0; octant < 8; ++octant) {
        const int32_t childIdx = nodes_[nodeIdx].children[octant];
        if (nodes_[childIdx].bounds.intersects(bodyBounds)) {
            insertIntoNode(childIdx, bodyIdx, bodyBounds, bodies);
        }
    }
}

void Octree::subdivideNode(int32_t nodeIdx, const std::vector<Body>& bodies) {
    const AABB parentBounds = nodes_[nodeIdx].bounds;
    const Vec3 center = parentBounds.center();
    const uint32_t childDepth = nodes_[nodeIdx].depth + 1;

    int32_t curEntry = nodes_[nodeIdx].firstEntry;
    nodes_[nodeIdx].firstEntry = -1;
    nodes_[nodeIdx].entryCount = 0;

    const int32_t baseChildIdx = static_cast<int32_t>(nodes_.size());
    nodes_.resize(nodes_.size() + 8);

    for (int octant = 0; octant < 8; ++octant) {
        const int32_t childIdx = baseChildIdx + octant;
        nodes_[nodeIdx].children[octant] = childIdx;
        nodes_[childIdx].bounds = makeOctantBounds(parentBounds, center, octant);
        nodes_[childIdx].depth = childDepth;
    }

    while (curEntry != -1) {
        const uint32_t bodyIdx = entries_[curEntry].bodyIdx;
        curEntry = entries_[curEntry].next;

        const AABB box = bodies[bodyIdx].bounds();
        for (int octant = 0; octant < 8; ++octant) {
            const int32_t childIdx = nodes_[nodeIdx].children[octant];
            if (nodes_[childIdx].bounds.intersects(box)) {
                insertIntoNode(childIdx, bodyIdx, box, bodies);
            }
        }
    }
}

bool Octree::leafOwnsPoint(const AABB& leafBounds, const Vec3& p) const {
    const bool inX = (p.x >= leafBounds.min.x) &&
                     (p.x < leafBounds.max.x ||
                      (leafBounds.max.x == worldBounds_.max.x && p.x <= leafBounds.max.x));
    const bool inY = (p.y >= leafBounds.min.y) &&
                     (p.y < leafBounds.max.y ||
                      (leafBounds.max.y == worldBounds_.max.y && p.y <= leafBounds.max.y));
    const bool inZ = (p.z >= leafBounds.min.z) &&
                     (p.z < leafBounds.max.z ||
                      (leafBounds.max.z == worldBounds_.max.z && p.z <= leafBounds.max.z));
    return inX && inY && inZ;
}

void Octree::detectCollisions(const std::vector<Body>& bodies,
                              std::vector<CollisionPair>& outPairs,
                              BroadPhaseStats* outStats) const {
    outPairs.clear();
    std::size_t checks = 0;

    for (const OctreeNode& node : nodes_) {
        if (!node.isLeaf() || node.entryCount < 2) {
            continue;
        }

        leafScratch_.clear();
        for (int32_t e = node.firstEntry; e != -1; e = entries_[e].next) {
            leafScratch_.push_back(entries_[e].bodyIdx);
        }

        const std::size_t count = leafScratch_.size();
        for (std::size_t i = 0; i < count; ++i) {
            const uint32_t idxA = leafScratch_[i];
            const Body& a = bodies[idxA];
            const AABB boxA = a.bounds();

            for (std::size_t j = i + 1; j < count; ++j) {
                const uint32_t idxB = leafScratch_[j];
                const Body& b = bodies[idxB];
                const AABB boxB = b.bounds();

                if (!boxA.intersects(boxB)) {
                    continue;
                }

                const Vec3 overlapMin{
                    std::max(boxA.min.x, boxB.min.x),
                    std::max(boxA.min.y, boxB.min.y),
                    std::max(boxA.min.z, boxB.min.z),
                };
                if (!leafOwnsPoint(node.bounds, clampPoint(overlapMin, worldBounds_))) {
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

void Octree::queryAABB(const AABB& region,
                       const std::vector<Body>& bodies,
                       std::vector<uint32_t>& outBodyIndices) const {
    outBodyIndices.clear();
    if (bodies.empty()) {
        return;
    }

    std::vector<uint8_t> visited(bodies.size(), 0);
    if (worldBounds_.intersects(region)) {
        queryNode(0, region, bodies, outBodyIndices, visited);
    }

    for (uint32_t idx : overflowIndices_) {
        if (!visited[idx] && bodies[idx].bounds().intersects(region)) {
            visited[idx] = 1;
            outBodyIndices.push_back(idx);
        }
    }
}

void Octree::queryNode(int32_t nodeIdx,
                       const AABB& region,
                       const std::vector<Body>& bodies,
                       std::vector<uint32_t>& outBodyIndices,
                       std::vector<uint8_t>& visited) const {
    const OctreeNode& node = nodes_[nodeIdx];
    if (!node.bounds.intersects(region)) {
        return;
    }

    if (node.isLeaf()) {
        for (int32_t e = node.firstEntry; e != -1; e = entries_[e].next) {
            const uint32_t idx = entries_[e].bodyIdx;
            if (!visited[idx] && bodies[idx].bounds().intersects(region)) {
                visited[idx] = 1;
                outBodyIndices.push_back(idx);
            }
        }
        return;
    }

    for (int octant = 0; octant < 8; ++octant) {
        queryNode(node.children[octant], region, bodies, outBodyIndices, visited);
    }
}

BroadPhaseStats Octree::computeStats(std::size_t candidateChecks) const {
    BroadPhaseStats stats;
    stats.structureUnits = nodes_.size();
    stats.candidateChecks = candidateChecks;

    for (const OctreeNode& node : nodes_) {
        if (node.depth > stats.maxDepthReached) {
            stats.maxDepthReached = node.depth;
        }
        if (node.isLeaf() && node.entryCount > 0) {
            ++stats.activeUnits;
        }
    }

    stats.memoryBytes = nodes_.size() * sizeof(OctreeNode) +
                        entries_.size() * sizeof(OctreeEntry) +
                        overflowIndices_.size() * sizeof(uint32_t);
    return stats;
}

}  // namespace octcol
