// Copyright (c) 2020 Robotics and Artificial Intelligence Lab, KAIST
//
// Any unauthorized copying, alteration, distribution, transmission,
// performance, display or use of this material is prohibited.
//
// All rights reserved.

#ifndef _RAISIM_GYM_ANYMAL_RAISIMGYM_ENV_ANYMAL_ENV_RANDOMHEIGHTMAPGENERATOR_HPP_
#define _RAISIM_GYM_ANYMAL_RAISIMGYM_ENV_ANYMAL_ENV_RANDOMHEIGHTMAPGENERATOR_HPP_

#include "raisim/World.hpp"

namespace raisim {

class RandomHeightMapGenerator {
 public:

  enum class GroundType : int {
    HEIGHT_MAP = 0,
    HEIGHT_MAP_DISCRETE,
    STEPS,
    STEPS_INCLINE,
    STAIRS,
    FLAT
  };

  RandomHeightMapGenerator() = default;

  void setSeed(int seed) {
    terrain_seed_ = seed;
  }

  bool setTerrainParams(GroundType groundType,
                        Eigen::Vector2d terrainParams) {
    switch (groundType) {
      case GroundType::HEIGHT_MAP:
        gridSize = 0.2;
        size = 20.0;
        nGrid = (int) (size / gridSize);
        terrainProperties_.frequency = terrainParams[0];
        terrainProperties_.zScale = terrainParams[1];
        terrainProperties_.xSize = size;
        terrainProperties_.ySize = size;
        terrainProperties_.xSamples = nGrid;
        terrainProperties_.ySamples = nGrid;
        terrainProperties_.fractalOctaves = 5;
        terrainProperties_.fractalLacunarity = 3.0;
        terrainProperties_.fractalGain = 0.45;
        terrainProperties_.seed = terrain_seed_;
        terrain_seed_ += 500;
        terrainProperties_.stepSize = 0.;
        return true;

      case GroundType::HEIGHT_MAP_DISCRETE:
        gridSize = 0.2;
        size = 20.0;
        nGrid = (int) (size / gridSize);
        terrainProperties_.frequency = 0.3;
        terrainProperties_.zScale = terrainParams[0];  // curriculumFactor * 1.2;
        terrainProperties_.xSize = size;
        terrainProperties_.ySize = size;
        terrainProperties_.xSamples = nGrid;
        terrainProperties_.ySamples = nGrid;
        terrainProperties_.fractalOctaves = 3;
        terrainProperties_.fractalLacunarity = 3.0;
        terrainProperties_.fractalGain = 0.45;
        terrainProperties_.seed = terrain_seed_;
        terrain_seed_ += 500;
        terrainProperties_.stepSize = terrainParams[1]; // 0.1 * curriculumFactor;
        return true;

      case GroundType::STEPS:
        gridSize = 0.02;
        size = 20.0;
        stepWidth = terrainParams[0];
        stepHeight = terrainParams[1];
        nGrid = (int) (size / gridSize);
        nBlock = (int) (size / stepWidth);
        nGridPerBlock = nGrid / nBlock;
        nGrid = nGridPerBlock * nBlock;  // remove blank part due to (int) operation
        size = nGrid * gridSize;  // remove blank part due to (int) operation
        return true;

      case GroundType::STEPS_INCLINE:
        gridSize = 0.1;
        size = 20.0;
        roughness = terrainParams[0];
        stepHeight = terrainParams[1];
        nGrid = (int) (size / gridSize);
        nBlock = 10;
        nGridPerBlock = nGrid / nBlock;
        nGrid = nGridPerBlock * nBlock;  // remove blank part due to (int) operation
        size = nGrid * gridSize;  // remove blank part due to (int) operation
        return true;

      case GroundType::STAIRS:
        gridSize = 0.02;
        size = 20.0;
//        safeZoneSize = 1.3;
        safeZoneSize = 0.;
        stepWidth = terrainParams[0];
        stepHeight = terrainParams[1];
        nGrid = (int) (size / gridSize);
        nGridSafeZone = (int) (safeZoneSize / gridSize);
        nBlock = (int) (size / stepWidth);
        nGridPerBlock = nGrid / nBlock;
        if (nBlock % 2 == 1)
          nBlock += 1;
        nGrid = nGridPerBlock * nBlock;  // remove blank part due to (int) operation
        size = nGrid * gridSize;  // remove blank part due to (int) operation
        return true;

      case GroundType::FLAT:
        size = 20.0;
        return true;
    }
    return true;
  }

  raisim::HeightMap *generateTerrain(raisim::World *world,
                                     GroundType groundType,
                                     std::mt19937 &gen,
                                     std::uniform_real_distribution<double> &uniDist) {
    std::vector<double> heightVec;
    std::unique_ptr<raisim::TerrainGenerator> genPtr;

    switch (groundType) {
      case GroundType::HEIGHT_MAP:
        terrainProperties_.fractalLacunarity = uniformSampler(1.0, 5.0, gen, uniDist);
        genPtr = std::make_unique<raisim::TerrainGenerator>(terrainProperties_);
        heightVec = genPtr->generatePerlinFractalTerrain();
        return world->addHeightMap(nGrid, nGrid, size, size, 0., 0., heightVec);

      case GroundType::HEIGHT_MAP_DISCRETE:
        genPtr = std::make_unique<raisim::TerrainGenerator>(terrainProperties_);
        heightVec = genPtr->generatePerlinFractalTerrain();
        return world->addHeightMap(nGrid, nGrid, size, size, 0., 0., heightVec);

      case GroundType::STEPS:
        heightVec.resize(nGrid * nGrid);
        for (int xBlock = 0; xBlock < nBlock; xBlock++) {
          for (int yBlock = 0; yBlock < nBlock; yBlock++) {
            double height = uniformSampler(0.0, stepHeight, gen, uniDist);
            for (int i = 0; i < nGridPerBlock; i++) {
              for (int j = 0; j < nGridPerBlock; j++) {
                heightVec[nGrid * (nGridPerBlock * xBlock + i) + (nGridPerBlock * yBlock + j)] = height;
              }
            }
          }
        }
        return world->addHeightMap(nGrid, nGrid, size, size, 0., 0., heightVec);

      case GroundType::STEPS_INCLINE:
        heightVec.resize(nGrid * nGrid);
        for(int xBlock = 0; xBlock < nGridPerBlock; xBlock++) {
          for(int yBlock = 0; yBlock < nGridPerBlock; yBlock++) {
            double height = uniformSampler(0.0, stepHeight, gen, uniDist);
            for(int i=0; i<nBlock; i++) {
              for(int j=0; j<nBlock; j++) {
                heightVec[nGrid * (nBlock * xBlock + i) + (nBlock * yBlock + j)] = height + xBlock * roughness;
              }
            }
          }
        }
        return world->addHeightMap(nGrid, nGrid, size, size, 0., 0., heightVec);

      case GroundType::STAIRS: {
        heightVec.resize((nGrid + nGridSafeZone) * nGrid);
        double randomizedStepHeight, accumulateHeight = 0.;
        for (int xBlock = 0; xBlock < nBlock + 1; xBlock++) {
          randomizedStepHeight = uniformSampler(stepHeight * 0.75, stepHeight, gen, uniDist);
          if (xBlock < nBlock) {
            for (int i = 0; i < nGrid * nGridPerBlock; i++) {
              heightVec[xBlock * nGrid * nGridPerBlock + i] = accumulateHeight;
            }
          }
          accumulateHeight += randomizedStepHeight;
        }
        return world->addHeightMap(nGrid + nGridSafeZone, nGrid, size + safeZoneSize, size, 0., 0., heightVec);
      }

      case GroundType::FLAT:
        nGrid = (int) (size / gridSize);
        heightVec.resize(nGrid * nGrid, 0.);
        return world->addHeightMap(nGrid, nGrid, size, size, 0., 0., heightVec);
    }
    return nullptr;
  }

  static double uniformSampler(const double &min, const double &max,
                               std::mt19937 &gen, std::uniform_real_distribution<double> &uniDist) {
    return (max + min) / 2. + (max - min) / 2. * uniDist(gen);
  };

 private:
  raisim::TerrainProperties terrainProperties_;
  int terrain_seed_, nGrid, nBlock, nGridPerBlock, nGridSafeZone;
  double gridSize = 0.02, size = 20.0, stepWidth, stepHeight, safeZoneSize, roughness;

};

}

#endif //_RAISIM_GYM_ANYMAL_RAISIMGYM_ENV_ANYMAL_ENV_RANDOMHEIGHTMAPGENERATOR_HPP_