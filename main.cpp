#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <random>
#include <complex>
#include <cmath>
#include <cassert>
#include <cstdio>
using namespace std;
#include "src/PTMCEngine.h"

int main(int argc, char *argv[]){
    try{
        if(argc!=2){throw invalid_argument("Usage: MC_CP2 inputfile (or EnergyAnsatz inputfile)");}
        Parameters Parameters_;
        Parameters_.Initialize(argv[1]);
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(Parameters_.NProcessors);
        cout<<"OpenMP threads = "<<Parameters_.NProcessors<<endl;
#else
        cout<<"Serial build (OpenMP disabled)"<<endl;
#endif
        mt19937_64 Generator_(Parameters_.RandomSeed);
        PTMCEngine MCEngine_(Parameters_,Generator_);
        MCEngine_.Create_Connections_wrt_site();
        MCEngine_.InitializeEngine();
        cout<<setprecision(12);
        string executable=argv[0];
        executable=executable.substr(executable.find_last_of("/\\")+1);
        if(executable=="EnergyAnsatz"){
            MCEngine_.Run_Ansatz("AFM_FQ");
            MCEngine_.Run_Ansatz("AFM_AFQ");
            MCEngine_.Run_Ansatz("FM_AFQ");
            MCEngine_.Run_Ansatz("FM_FQ");
            MCEngine_.Run_Ansatz("FM_AFQ_pZmXY");
        }
        else{MCEngine_.RUN_MC();}
        cout<<"--------THE END--------"<<endl;
    }
    catch(const exception &error){
        cerr<<"Error: "<<error.what()<<endl;
        return 1;
    }
    return 0;
}
