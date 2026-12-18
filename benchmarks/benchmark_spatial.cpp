#include "brute_force.hpp"
#include "math3d.hpp"
#include "octree.hpp"
#include "simulation.hpp"
#include "uniform_grid.hpp"

#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace octcol;

namespace {

using Clock = std::chrono::steady_clock;

struct BenchRow {
    std::string scenario;
    std::size_t n = 0;
    std::string method;
    double rebuildMs = 0.0;
    double queryMs = 0.0;
    double totalMs = 0.0;
    std::size_t memoryBytes = 0;
    std::size_t structureUnits = 0;
    std::size_t activeUnits = 0;
    std::size_t candidateChecks = 0;
    std::size_t pairsFound = 0;
};

double toMs(Clock::duration d) {
    return std::chrono::duration<double, std::milli>(d).count();
}

template <typename Structure>
BenchRow runStructureBench(const std::string& scenario,
                           std::size_t n,
                           const std::string& method,
                           Structure& structure,
                           const SimulationScene& baseScene,
                           const SimulationConfig& simCfg,
                           int warmupFrames,
                           int measuredFrames) {
    SimulationScene scene = baseScene;
    std::vector<CollisionPair> pairs;
    BroadPhaseStats stats;

    for (int f = 0; f < warmupFrames; ++f) {
        stepSimulation(scene, simCfg, 1.0f / 60.0f);
        structure.rebuild(scene.bodies);
        structure.detectCollisions(scene.bodies, pairs, &stats);
    }

    double rebuildAccum = 0.0;
    double queryAccum = 0.0;
    std::size_t memSum = 0;
    std::size_t unitsSum = 0;
    std::size_t activeSum = 0;
    std::size_t checksSum = 0;
    std::size_t pairsSum = 0;

    for (int f = 0; f < measuredFrames; ++f) {
        stepSimulation(scene, simCfg, 1.0f / 60.0f);

        const auto t0 = Clock::now();
        structure.rebuild(scene.bodies);
        const auto t1 = Clock::now();
        structure.detectCollisions(scene.bodies, pairs, &stats);
        const auto t2 = Clock::now();

        rebuildAccum += toMs(t1 - t0);
        queryAccum += toMs(t2 - t1);
        memSum += stats.memoryBytes;
        unitsSum += stats.structureUnits;
        activeSum += stats.activeUnits;
        checksSum += stats.candidateChecks;
        pairsSum += pairs.size();
    }

    const double inv = 1.0 / static_cast<double>(measuredFrames);
    BenchRow row;
    row.scenario = scenario;
    row.n = n;
    row.method = method;
    row.rebuildMs = rebuildAccum * inv;
    row.queryMs = queryAccum * inv;
    row.totalMs = row.rebuildMs + row.queryMs;
    row.memoryBytes = memSum / static_cast<std::size_t>(measuredFrames);
    row.structureUnits = unitsSum / static_cast<std::size_t>(measuredFrames);
    row.activeUnits = activeSum / static_cast<std::size_t>(measuredFrames);
    row.candidateChecks = checksSum / static_cast<std::size_t>(measuredFrames);
    row.pairsFound = pairsSum / static_cast<std::size_t>(measuredFrames);
    return row;
}

BenchRow runBruteForceBench(const std::string& scenario,
                            std::size_t n,
                            const SimulationScene& baseScene,
                            const SimulationConfig& simCfg,
                            int measuredFrames) {
    SimulationScene scene = baseScene;
    std::vector<CollisionPair> pairs;
    BroadPhaseStats stats;

    double queryAccum = 0.0;
    std::size_t checksSum = 0;
    std::size_t pairsSum = 0;

    for (int f = 0; f < measuredFrames; ++f) {
        stepSimulation(scene, simCfg, 1.0f / 60.0f);
        const auto t0 = Clock::now();
        BruteForceDetector::detectCollisions(scene.bodies, pairs, &stats);
        const auto t1 = Clock::now();
        queryAccum += toMs(t1 - t0);
        checksSum += stats.candidateChecks;
        pairsSum += pairs.size();
    }

    const double inv = 1.0 / static_cast<double>(measuredFrames);
    BenchRow row;
    row.scenario = scenario;
    row.n = n;
    row.method = "BruteForce";
    row.rebuildMs = 0.0;
    row.queryMs = queryAccum * inv;
    row.totalMs = row.queryMs;
    row.memoryBytes = 0;
    row.structureUnits = 0;
    row.activeUnits = 0;
    row.candidateChecks = checksSum / static_cast<std::size_t>(measuredFrames);
    row.pairsFound = pairsSum / static_cast<std::size_t>(measuredFrames);
    return row;
}

void printTable(const std::vector<BenchRow>& rows) {
    std::cout << std::left
              << std::setw(11) << "Scenario"
              << std::right
              << std::setw(7) << "N" << "  "
              << std::left << std::setw(14) << "Method"
              << std::right
              << std::setw(10) << "Build(ms)"
              << std::setw(10) << "Query(ms)"
              << std::setw(10) << "Total(ms)"
              << std::setw(11) << "Mem(KB)"
              << std::setw(11) << "Units"
              << std::setw(11) << "Checks"
              << std::setw(9) << "Pairs"
              << "\n";
    std::cout << std::string(104, '-') << "\n";

    std::cout << std::fixed << std::setprecision(3);
    for (const auto& r : rows) {
        std::cout << std::left
                  << std::setw(11) << r.scenario
                  << std::right
                  << std::setw(7) << r.n << "  "
                  << std::left << std::setw(14) << r.method
                  << std::right
                  << std::setw(10) << r.rebuildMs
                  << std::setw(10) << r.queryMs
                  << std::setw(10) << r.totalMs
                  << std::setw(11) << std::setprecision(1) << (static_cast<double>(r.memoryBytes) / 1024.0)
                  << std::setprecision(3)
                  << std::setw(11) << r.structureUnits
                  << std::setw(11) << r.candidateChecks
                  << std::setw(9) << r.pairsFound
                  << "\n";
    }
}

void writeCsv(const std::string& path, const std::vector<BenchRow>& rows) {
    std::ofstream out(path);
    if (!out) {
        std::cerr << "Warning: failed to open CSV output path: " << path << "\n";
        return;
    }
    out << "scenario,n,method,rebuild_ms,query_ms,total_ms,memory_bytes,structure_units,active_units,candidate_checks,pairs\n";
    for (const auto& r : rows) {
        out << r.scenario << ","
            << r.n << ","
            << "\"" << r.method << "\","
            << r.rebuildMs << ","
            << r.queryMs << ","
            << r.totalMs << ","
            << r.memoryBytes << ","
            << r.structureUnits << ","
            << r.activeUnits << ","
            << r.candidateChecks << ","
            << r.pairsFound << "\n";
    }
    std::cout << "\nWrote benchmark CSV to: " << path << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::string csvPath;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--csv" && i + 1 < argc) {
            csvPath = argv[++i];
        }
    }

    const AABB worldBounds{{-1000.0f, -1000.0f, -1000.0f}, {1000.0f, 1000.0f, 1000.0f}};
    const std::vector<std::size_t> objectCounts = {500, 1000, 2500, 5000, 10000};
    const std::vector<std::pair<DistributionMode, std::string>> scenarios = {
        {DistributionMode::Uniform, "Uniform"},
        {DistributionMode::Clustered, "Clustered"},
    };

    const OctreeConfig octCfg{};
    const UniformGridConfig grid32{32};
    const UniformGridConfig grid64{64};

    constexpr int warmupFrames = 3;
    constexpr int measuredFrames = 20;

    std::vector<BenchRow> rows;

    for (const auto& [mode, label] : scenarios) {
        for (std::size_t n : objectCounts) {
            SimulationConfig simCfg;
            simCfg.worldBounds = worldBounds;
            simCfg.bodyCount = n;

            const SimulationScene baseScene = generateScene(simCfg, mode);

            Octree octree(worldBounds, octCfg);
            rows.push_back(runStructureBench(
                label, n, "Octree(16,d7)", octree, baseScene, simCfg, warmupFrames, measuredFrames));

            UniformGrid3D g32(worldBounds, grid32);
            rows.push_back(runStructureBench(
                label, n, "Grid(R=32)", g32, baseScene, simCfg, warmupFrames, measuredFrames));

            UniformGrid3D g64(worldBounds, grid64);
            rows.push_back(runStructureBench(
                label, n, "Grid(R=64)", g64, baseScene, simCfg, warmupFrames, measuredFrames));

            if (n <= 5000) {
                rows.push_back(runBruteForceBench(label, n, baseScene, simCfg, 5));
            }
        }
    }

    printTable(rows);
    if (!csvPath.empty()) {
        writeCsv(csvPath, rows);
    }

    return 0;
}
