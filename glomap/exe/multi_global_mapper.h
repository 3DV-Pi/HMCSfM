#pragma once

#include "glomap/controllers/multi_global_mapper.h"

namespace MGSfM {

int RunMGSfM(int argc, char** argv);

int RunMGSfMResume(int argc, char** argv);

int Evaluation(int argc, char** argv);
}  // namespace MGSfM