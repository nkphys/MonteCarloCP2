#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cassert>
#include <cstdio>
using namespace std;
#include "src/PTMCEngine.h"

// Check the actual MC energy routine on the eight configurations in PDF equations (23)-(30).
int main(int argc, char **argv){
    try{
        if(argc!=2){throw invalid_argument("Usage: validate_engine input.inp");}
        Parameters p;
        p.Initialize(argv[1]);
        mt19937_64 generator(p.RandomSeed);
        PTMCEngine mc(p,generator);
        mc.Create_Connections_wrt_site();
        mc.InitializeEngine();
        int La=int(p.matchstring("parameters_used.inp","La"));
        int Lb=int(p.matchstring("parameters_used.inp","Lb"));
        int cells=p.ns/8;
        const int signsA[8]={1,-1,1,-1,-1,1,-1,1};
        const int signsB[8]={1,-1,1,-1,1,-1,1,-1};
        ifstream reference("reference_energies.dat");
        if(!reference){throw runtime_error("Cannot open reference_energies.dat");}
        string state;
        double expected;
        int checked=0;
        while(reference>>state>>expected){
            for(int site=0;site<p.ns;site++){
                int alpha=site%8;
                int ib=((site/8)/La)%Lb;
                bool family1=(alpha==0 || alpha==2 || alpha==5 || alpha==7);
                int sign=1;
                if(state=="A"){sign=signsA[alpha];}
                if(state=="B"){sign=signsB[alpha];}
                if(state=="C" && alpha==0){sign=-1;}
                if(state=="D" && family1 && ib%2==1){sign=-1;}
                if(state=="G" && ib%2==1){sign=-1;}
                double theta=(sign==1) ? 0 : PI;
                if(state=="X" || (state=="Y" && family1)){theta=0.5*PI;}
                mc.theta_O3[0][site]=theta;
                mc.phi_O3[0][site]=0;
                mc.Update_LocalOprs(site,0);
            }
            double actual=mc.Calculate_TotalE(0)/cells;
            if(abs(actual-expected)>1e-10*(1+abs(expected))){
                cerr<<state<<": actual "<<actual<<", expected "<<expected<<endl;
                throw runtime_error("Reference-state energy mismatch");
            }
            cout<<setprecision(12)<<state<<" E/cell = "<<actual<<" (matches PDF)"<<endl;
            checked++;
        }
        if(checked!=8){throw runtime_error("Expected all eight reference states");}
        cout<<"All eight states passed in the actual C++ engine"<<endl;
    }
    catch(const exception &error){cerr<<error.what()<<endl; return 1;}
    return 0;
}
