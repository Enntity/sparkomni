// SPDX-License-Identifier: Apache-2.0
// Standalone native launcher for SparkOmni built out-of-tree against the public Glitter SDK.
extern "C" int glitter_sparkle_serve_main(int argc, char** argv);

int main(int argc, char** argv) {
  return glitter_sparkle_serve_main(argc - 1, argv + 1);
}
