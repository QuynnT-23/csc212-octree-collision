#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace octcol {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }

    Vec3& operator+=(const Vec3& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }

    Vec3& operator-=(const Vec3& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }

    static constexpr float dot(const Vec3& a, const Vec3& b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    constexpr float lengthSq() const { return x * x + y * y + z * z; }

    float length() const { return std::sqrt(lengthSq()); }

    static constexpr float distanceSq(const Vec3& a, const Vec3& b) {
        return (a - b).lengthSq();
    }
};

struct AABB {
    Vec3 min;
    Vec3 max;

    constexpr AABB() = default;
    constexpr AABB(const Vec3& min_, const Vec3& max_) : min(min_), max(max_) {}

    constexpr Vec3 center() const { return (min + max) * 0.5f; }
    constexpr Vec3 size() const { return max - min; }
    constexpr Vec3 halfExtents() const { return (max - min) * 0.5f; }

    constexpr bool intersects(const AABB& o) const {
        return (min.x <= o.max.x && max.x >= o.min.x) &&
               (min.y <= o.max.y && max.y >= o.min.y) &&
               (min.z <= o.max.z && max.z >= o.min.z);
    }

    constexpr bool contains(const AABB& o) const {
        return (o.min.x >= min.x && o.max.x <= max.x) &&
               (o.min.y >= min.y && o.max.y <= max.y) &&
               (o.min.z >= min.z && o.max.z <= max.z);
    }

    constexpr bool containsPoint(const Vec3& p) const {
        return (p.x >= min.x && p.x <= max.x) &&
               (p.y >= min.y && p.y <= max.y) &&
               (p.z >= min.z && p.z <= max.z);
    }
};

struct Body {
    uint32_t id = 0;
    Vec3 position;
    Vec3 velocity;
    float radius = 1.0f;

    constexpr AABB bounds() const {
        const Vec3 r{radius, radius, radius};
        return {position - r, position + r};
    }
};

struct CollisionPair {
    uint32_t a = 0;
    uint32_t b = 0;

    constexpr CollisionPair() = default;
    constexpr CollisionPair(uint32_t id1, uint32_t id2)
        : a(id1 < id2 ? id1 : id2), b(id1 < id2 ? id2 : id1) {}

    constexpr bool operator==(const CollisionPair& o) const { return a == o.a && b == o.b; }
    constexpr bool operator<(const CollisionPair& o) const {
        return (a < o.a) || (a == o.a && b < o.b);
    }
};

struct BroadPhaseStats {
    std::size_t memoryBytes = 0;
    std::size_t structureUnits = 0;  // Octree nodes or grid cells
    std::size_t activeUnits = 0;     // Non-empty leaves/cells
    std::size_t candidateChecks = 0; // Narrow-phase sphere checks performed
    std::size_t maxDepthReached = 0; // Applicable to Octree
};

inline bool spheresCollide(const Body& a, const Body& b) {
    const float rSum = a.radius + b.radius;
    return Vec3::distanceSq(a.position, b.position) <= (rSum * rSum);
}

}  // namespace octcol
