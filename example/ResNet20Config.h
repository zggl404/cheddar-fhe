#pragma once

#include "extension/BootParameterLiteral.h"

namespace cheddar::resnet {

// The two L16 profiles share the exact 51-limb Q chain. Replanning from
// bit targets may choose different residues, terminal primes or level pairs.
inline ResolvedBootConfig<uint32_t> ResolveResNet20L16(int id) {
  if (id != 2 && id != 3) throw std::invalid_argument("expected ResNet20 config 2 or 3");
  ParametersLiteral<uint32_t> spec;
  spec.log_degree = 16;
  spec.log_default_scale = 40;
  spec.default_encryption_level = 19;
  spec.dense_hamming_weight = 32768;
  spec.sparse_hamming_weight = 32;
  spec.main_primes = {
      974258177, 1074266113, 1193803777, 999424001, 989986817, 1073872897,
      1175584769, 1007681537, 957349889, 1073479681, 1215692801, 991297537,
      998244353, 1081212929, 1157890049, 1012006913, 964558849, 1071513601,
      1209139201, 993918977, 980156417, 1083703297, 1176764417, 1000210433,
      949616641, 1070727169, 1231159297, 498597889, 576716801, 474611713,
      610926593, 487456769, 584581121, 478937089, 604635137, 495452161,
      581959681, 475267073, 606339073, 492175361, 586285057, 483655681,
      595591169, 1068236801, 1065484289, 1064697857, 1062862849};
  spec.terminal_primes = {
      30539777, 37224449, 33292289, 32899073};
  spec.auxiliary_primes = {
      2147352577, 2146959361, 2146041857, 2144468993,
      2142502913, 2135818241, 2135162881, 2135031809};
  if (id == 3) spec.auxiliary_primes.pop_back();
  spec.level_config = {
      {0,2}, {3,0}, {1,4}, {4,2}, {7,0}, {5,4}, {8,2}, {11,0},
      {9,4}, {12,2}, {15,0}, {13,4}, {16,2}, {19,0}, {17,4}, {20,2},
      {23,0}, {21,4}, {24,2}, {27,0}, {29,0}, {31,0}, {33,0}, {35,0},
      {37,0}, {39,0}, {41,0}, {43,0}, {45,0}, {47,0}, {47,2}, {47,4}};
  const BootParametersLiteral boot{4, 3, 5, 58};
  auto parameters = ResolveBootParametersLiteral(spec, boot);
  const auto resolved = NewBootParametersFromLiteral(parameters, boot);
  return {std::move(parameters), resolved, 16384};
}

}  // namespace cheddar::resnet
