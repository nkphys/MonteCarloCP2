#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cassert>
#include <cstdio>
using namespace std;
#include "src/PTMCEngine.h"

void close(double a, double b, double tolerance=1e-10){
    if(abs(a-b)>tolerance*(1+abs(a)+abs(b))){
        cerr<<setprecision(17)<<a<<" != "<<b<<endl;
        throw runtime_error("Numerical comparison failed");
    }
}

// Independent evaluator: use the original text terms and the uncached coordinates.
complex<double> reference_op(PTMCEngine &mc, string name, int i, int Ti){
    complex<double> sx,sy,sz,sx2,sy2,sz2;
    if(mc.SiteTags[i]=="CP2"){
        double r=sqrt(mc.theta2_[Ti][i]);
        complex<double> x=polar(sqrt(r*mc.theta1_[Ti][i]),0.5*PI-mc.phi1_[Ti][i]);
        complex<double> y=polar(sqrt(r*(1-mc.theta1_[Ti][i])),0.5*PI-mc.phi2_[Ti][i]);
        complex<double> z=polar(sqrt(1-r),0.5*PI-mc.phi3_[Ti][i]);
        sx=-2*imag(y*conj(z)); sy=-2*imag(z*conj(x)); sz=-2*imag(x*conj(y));
        sx2=1-norm(x); sy2=1-norm(y); sz2=1-norm(z);
        if(name=="d1"){return x;} if(name=="d2"){return y;} if(name=="d3"){return z;}
        if(name=="Qyz"){return -2*real(conj(y)*z);}
        if(name=="iQyz"){return -2.0*iota_complex*real(conj(y)*z);}
        if(name=="Qxz"){return -2*real(conj(x)*z);}
    }
    else{
        double spin=mc.SiteSpinVal[i],theta=mc.theta_O3[Ti][i],phi=mc.phi_O3[Ti][i];
        sx=spin*sin(theta)*cos(phi); sy=spin*sin(theta)*sin(phi); sz=spin*cos(theta);
        sx2=sx*sx; sy2=sy*sy; sz2=sz*sz;
    }
    if(name=="Sx"){return sx;} if(name=="Sy"){return sy;} if(name=="Sz"){return sz;}
    if(name=="Sx2"){return sx2;} if(name=="Sy2"){return sy2;} if(name=="Sz2"){return sz2;}
    if(name=="Sp"){return sx+iota_complex*sy;} if(name=="Sm"){return sx-iota_complex*sy;}
    if(name=="iSy"){return iota_complex*sy;}
    throw runtime_error("Unknown reference operator");
}

double reference_energy(Parameters &p, PTMCEngine &mc, int Ti){
    complex<double> total=0;
    for(size_t f=0;f<p.Connections.size();f++){
        for(size_t row=0;row<p.Connections[f].size();row++){
            stringstream input(p.Connections[f][row]);
            int n; input>>n;
            vector<string> names(n); vector<int> sites(n);
            for(int k=0;k<n;k++){input>>names[k];}
            for(int k=0;k<n;k++){input>>sites[k];}
            double coupling; input>>coupling;
            complex<double> term=coupling;
            for(int k=0;k<n;k++){term*=reference_op(mc,names[k],sites[k],Ti);}
            total+=term;
        }
    }
    close(total.imag(),0);
    return total.real();
}

int main(int argc, char **argv){
    try{
        if(argc!=2){return 2;}
        Parameters p; p.Initialize(argv[1]);
        mt19937_64 rng(p.RandomSeed);
        PTMCEngine mc(p,rng);
        mc.Create_Connections_wrt_site(); mc.InitializeEngine();
        const string names[]={"Sx","Sy","Sz","Sp","Sm","Sx2","Sy2","Sz2","iSy","Qyz","iQyz","Qxz","d1","d2","d3"};
        for(int Ti=0;Ti<p.N_temperature_slices;Ti++){
            close(mc.Calculate_TotalE(Ti),reference_energy(p,mc,Ti));
            for(int i=0;i<p.ns;i++){
                int count=(mc.SiteTags[i]=="CP2") ? 15 : 8;
                for(int k=0;k<count;k++){
                    complex<double> a=mc.GetLocalOprExp(names[k],i,Ti),b=reference_op(mc,names[k],i,Ti);
                    close(a.real(),b.real()); close(a.imag(),b.imag());
                }
                if(mc.SiteTags[i]=="CP2"){
                    close(norm(mc.GetLocalOprExp("d1",i,Ti))+norm(mc.GetLocalOprExp("d2",i,Ti))+norm(mc.GetLocalOprExp("d3",i,Ti)),1);
                    close((mc.GetLocalOprExp("Sx2",i,Ti)+mc.GetLocalOprExp("Sy2",i,Ti)+mc.GetLocalOprExp("Sz2",i,Ti)).real(),2);
                }
                else{
                    close(norm(mc.GetLocalOprExp("Sx",i,Ti))+norm(mc.GetLocalOprExp("Sy",i,Ti))+norm(mc.GetLocalOprExp("Sz",i,Ti)),mc.SiteSpinVal[i]*mc.SiteSpinVal[i]);
                }
            }
        }
        // Verify independent-site groups against every original interaction, including repeated sites.
        vector<int> colors(p.ns,-1);
        for(size_t c=0;c<mc.ColorSites.size();c++){
            for(int site:mc.ColorSites[c]){colors[site]=int(c);}
        }
        if(p.Parallel_Mode=="sites"){
            for(size_t c=0;c<mc.ConnectionValue.size();c++){
                for(size_t a=mc.ConnectionStart[c];a<mc.ConnectionStart[c+1];a++){
                    for(size_t b=a+1;b<mc.ConnectionStart[c+1];b++){
                        int i=mc.ConnectionSites[a],j=mc.ConnectionSites[b];
                        if(i!=j && colors[i]==colors[j]){throw runtime_error("Conflicting sites share a color");}
                    }
                }
            }
        }
        for(int trial=0;trial<120;trial++){
            int Ti=trial%p.N_temperature_slices,site=(trial*17)%p.ns;
            double before=reference_energy(p,mc,Ti),local=mc.Get_Local_Energy(site,Ti);
            mc.FieldThrow(site,Ti,Ti); mc.Update_LocalOprs(site,Ti);
            double after=reference_energy(p,mc,Ti);
            close(after-before,mc.Get_Local_Energy(site,Ti)-local);
            close(after,mc.Calculate_TotalE(Ti));
            double delta=mc.Attempt_Update(site,Ti,2.0,Ti);
            close(reference_energy(p,mc,Ti)-after,delta);
        }
        for(int Ti=0;Ti<p.N_temperature_slices;Ti++){mc.ReplicaEnergy[Ti]=mc.Calculate_TotalE(Ti);}
        // Exercises real OpenMP sweeps, replica swaps, measurements, and the final energy audit.
        mc.RUN_MC();
        cout<<"Reference energy and normalization checks passed"<<endl;
    }
    catch(const exception &e){cerr<<e.what()<<endl; return 1;}
}
