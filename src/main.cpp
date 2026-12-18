#include "math3d.hpp"
#include "octree.hpp"
#include "simulation.hpp"
#include "uniform_grid.hpp"

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace octcol;

int main(int argc, char** argv) {
    DistributionMode mode = DistributionMode::Clustered;
    std::size_t bodyCount = 2500;
    int frames = 120;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--uniform") {
            mode = DistributionMode::Uniform;
        } else if (arg == "--clustered") {
            mode = DistributionMode::Clustered;
        } else if (arg == "--mixed") {
            mode = DistributionMode::Mixed;
        } else if (arg == "--count" && i + 1 < argc) {
            bodyCount = static_cast<std::size_t>(std::stoul(argv[++i]));
        } else if (arg == "--frames" && i + 1 < argc) {
            frames = std::stoi(argv[++i]);
        }
    }

    SimulationConfig cfg;
    cfg.bodyCount = bodyCount;

    SimulationScene octScene = generateScene(cfg, mode);
    SimulationScene gridScene = octScene;

    Octree octree(cfg.worldBounds, OctreeConfig{});
    UniformGrid3D grid32(cfg.worldBounds, {32});
    UniformGrid3D grid64(cfg.worldBounds, {64});

    std::vector<CollisionPair> octPairs;
    std::vector<CollisionPair> grid32Pairs;
    std::vector<CollisionPair> grid64Pairs;
    BroadPhaseStats octStats;
    BroadPhaseStats grid32Stats;
    BroadPhaseStats grid64Stats;

    double octMs = 0.0;
    double grid32Ms = 0.0;
    double grid64Ms = 0.0;

    for (int f = 0; f < frames; ++f) {
        stepSimulation(octScene, cfg, 1.0f / 60.0f);
        stepSimulation(gridScene, cfg, 1.0f / 60.0f);

        const auto t0 = std::chrono::steady_clock::now();
        octree.rebuild(octScene.bodies);
        octree.detectCollisions(octScene.bodies, octPairs, &octStats);
        const auto t1 = std::chrono::steady_clock::now();

        grid32.rebuild(gridScene.bodies);
        grid32.detectCollisions(gridScene.bodies, grid32Pairs, &grid32Stats);
        const auto t2 = std::chrono::steady_clock::now();

        grid64.rebuild(gridScene.bodies);
        grid64.detectCollisions(gridScene.bodies, grid64Pairs, &grid64Stats);
        const auto t3 = std::chrono::steady_clock::now();

        octMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
        grid32Ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
        grid64Ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }

    const char* scenarioName = (mode == DistributionMode::Uniform)
                                   ? "Uniform"
                                   : ((mode == DistributionMode::Mixed) ? "Mixed (Clustered + Uniform)"
                                                                        : "Clustered (Orbiting)");
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "CSC 212 Octree Collision Simulation (CLI preview)\n"
              << "  Scenario : " << scenarioName << "\n"
              << "  Bodies   : " << bodyCount << " (" << frames << " frames)\n"
              << "  Octree   : " << (octMs / frames) << " ms/frame, "
              << (static_cast<double>(octStats.memoryBytes) / 1024.0) << " KB, "
              << octStats.structureUnits << " nodes, "
              << octPairs.size() << " final pairs\n"
              << "  Grid(32) : " << (grid32Ms / frames) << " ms/frame, "
              << (static_cast<double>(grid32Stats.memoryBytes) / 1024.0) << " KB, "
              << grid32Stats.structureUnits << " cells, "
              << grid32Pairs.size() << " final pairs\n"
              << "  Grid(64) : " << (grid64Ms / frames) << " ms/frame, "
              << (static_cast<double>(grid64Stats.memoryBytes) / 1024.0) << " KB, "
              << grid64Stats.structureUnits << " cells, "
              << grid64Pairs.size() << " final pairs\n";
    return 0;
}
