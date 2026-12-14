#ifndef STATIC_STRUCTURE_FACTOR_H
#define STATIC_STRUCTURE_FACTOR_H

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

// Coordinates are in units of the crystal translations. H,K,L are in r.l.u.
class StaticStructureFactor {
public:
    vector<array<double,3>> Spins;

    void Initialize(const string &filename, const string &range, int sites, int temperatures, int threads);
    void Measure(int t, int count);
    void Write(int set, int t, double temperature, int count);

private:
    int Nsites, Nbasis, Nthreads;
    int Length[3], First[3], Points[3];
    vector<int> Site;
    vector<array<double,3>> Basis;
    vector<complex<double>> Root[3], BasisPhase[3];
    vector<array<complex<double>,3>> Fourier, Work;
    vector<vector<array<double,3>>> Mean;

    void Read_Coordinates(const string &filename);
    void Transform(int axis, int stride);
};

void StaticStructureFactor::Read_Coordinates(const string &filename){
    ifstream input(filename.c_str());
    if(!input){throw runtime_error("Cannot open File_Coordinates: "+filename);}
    vector<array<int,3>> cell(Nsites);
    vector<array<double,3>> offset(Nsites);
    vector<int> label(Nsites,0);
    Length[0]=Length[1]=Length[2]=0;
    Nbasis=0;
    string line;
    while(getline(input,line)){
        line=line.substr(0,line.find('#'));
        if(line.find_first_not_of(" \t\r")==string::npos){continue;}
        stringstream row(line);
        int i, alpha=1, family;
        array<int,3> r;
        if(!(row>>i>>r[0]>>r[1]>>r[2]) || i<0 || i>=Nsites || label[i]!=0){
            throw invalid_argument("Invalid or duplicate coordinate site: "+line);
        }
        // The four-column simple lattice has one atom at each cell origin.
        // The extended format supplies the total fractional position R + delta.
        array<double,3> delta={{0,0,0}};
        row>>ws;
        if(!row.eof()){
            if(!(row>>alpha>>family>>delta[0]>>delta[1]>>delta[2]) || alpha<1 || alpha>Nsites){
                throw invalid_argument("Invalid basis label or fractional coordinates: "+line);
            }
            for(int d=0;d<3;d++){
                delta[d]-=r[d];
                if(!isfinite(delta[d]) || delta[d]<0 || delta[d]>=1){
                    throw invalid_argument("Fractional position outside its cell: "+line);
                }
            }
        }
        for(int d=0;d<3;d++){
            if(r[d]<0 || r[d]>=Nsites){throw invalid_argument("Invalid cell index: "+line);}
            Length[d]=max(Length[d],r[d]+1);
        }
        Nbasis=max(Nbasis,alpha);
        label[i]=alpha;
        cell[i]=r;
        offset[i]=delta;
    }
    long long total=Nbasis;
    for(int d=0;d<3;d++){
        total*=Length[d];
        if(total>Nsites){throw invalid_argument("Coordinate grid exceeds Nsites");}
    }
    if(total!=Nsites){throw invalid_argument("Incomplete coordinate grid for Nsites");}

    // File order and global site numbering need not follow the cell ordering.
    Site.assign(Nsites,-1);
    Basis.resize(Nbasis);
    vector<bool> seen(Nbasis,false);
    for(int i=0;i<Nsites;i++){
        if(label[i]==0){throw invalid_argument("Missing coordinates for site "+to_string(i));}
        int a=label[i]-1;
        int n=cell[i][0]+Length[0]*(cell[i][1]+Length[1]*cell[i][2]);
        int index=a+Nbasis*n;
        if(Site[index]!=-1){throw invalid_argument("Duplicate basis site in a unit cell");}
        Site[index]=i;
        if(!seen[a]){Basis[a]=offset[i]; seen[a]=true;}
        for(int d=0;d<3;d++){
            if(abs(offset[i][d]-Basis[a][d])>1e-8){
                throw invalid_argument("Inconsistent fractional offset for basis label "+to_string(a+1));
            }
        }
    }
}

void StaticStructureFactor::Initialize(const string &filename, const string &range,
                                       int sites, int temperatures, int threads){
    Nsites=sites;
    Nthreads=threads;
    Read_Coordinates(filename);
    stringstream limits(range);
    size_t nq=1;
    const double twopi=2*acos(-1.0);
    for(int d=0;d<3;d++){
        int n=Length[d];
        First[d]=0;
        Points[d]=n;
        if(!range.empty()){
            double low,high;
            if(!(limits>>low>>high) || !isfinite(low) || !isfinite(high) || low>high){
                throw invalid_argument("StructureFactor_Range expects Hmin Hmax Kmin Kmax Lmin Lmax");
            }
            double first=ceil(low*n-1e-10), last=floor(high*n+1e-10);
            if(last<first || first<numeric_limits<int>::min() || last>numeric_limits<int>::max()
               || last-first+1>numeric_limits<int>::max()){
                throw invalid_argument("Empty or oversized structure factor grid");
            }
            First[d]=int(first);
            Points[d]=int(last-first+1);
        }
        if(nq>vector<array<double,3>>().max_size()/Points[d]){
            throw invalid_argument("Structure factor grid too large");
        }
        nq*=Points[d];
        Root[d].resize(n);
        for(int j=0;j<n;j++){Root[d][j]=polar(1.0,twopi*j/n);}
        BasisPhase[d].resize(size_t(Points[d])*Nbasis);
        for(int j=0;j<Points[d];j++){
            double q=double(First[d]+j)/n;
            for(int a=0;a<Nbasis;a++){
                BasisPhase[d][size_t(j)*Nbasis+a]=polar(1.0,twopi*q*Basis[a][d]);
            }
        }
    }
    string extra;
    if(limits>>extra){throw invalid_argument("Too many StructureFactor_Range limits");}
    Spins.resize(sites);
    Fourier.resize(sites);
    Work.resize(sites);
    Mean.resize(temperatures);
    for(int t=0;t<temperatures;t++){Mean[t].resize(nq);}
    cout<<"Static structure factor: "<<nq<<" momenta per temperature, "<<Nbasis<<" sites per cell"<<endl;
}

// Transform the cell indices one axis at a time, keeping each basis atom separate.
// Adjacent entries on this axis are 'stride' elements apart in the flat array.
void StaticStructureFactor::Transform(int axis, int stride){
    int n=Length[axis];
    if(n==1){return;}
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(Nthreads) if(Nsites>=2048)
#endif
    for(int i=0;i<Nsites;i++){
        int q=(i/stride)%n;
        int start=i-q*stride;
        array<complex<double>,3> sum={};
        int phase=0;
        for(int r=0;r<n;r++){
            const auto &spin=Fourier[start+r*stride];
            complex<double> factor=Root[axis][phase];
            for(int m=0;m<3;m++){sum[m]+=factor*spin[m];}
            phase+=q;
            if(phase>=n){phase-=n;}
        }
        Work[i]=sum;
    }
    Fourier.swap(Work);
}

void StaticStructureFactor::Measure(int t, int count){
    for(int i=0;i<Nsites;i++){
        for(int m=0;m<3;m++){Fourier[i][m]=Spins[Site[i]][m];}
    }
    Transform(0,Nbasis);
    Transform(1,Nbasis*Length[0]);
    Transform(2,Nbasis*Length[0]*Length[1]);

    // Only the cell transform is periodic under H,K,L -> H,K,L + integers.
    // Combine basis amplitudes at the actual Q before squaring.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(Nthreads) if(Mean[t].size()>=1024)
#endif
    for(size_t p=0;p<Mean[t].size();p++){
        size_t h=p%Points[0], k=(p/Points[0])%Points[1], l=p/Points[0]/Points[1];
        int ia=(First[0]+int(h))%Length[0]; if(ia<0){ia+=Length[0];}
        int ib=(First[1]+int(k))%Length[1]; if(ib<0){ib+=Length[1];}
        int ic=(First[2]+int(l))%Length[2]; if(ic<0){ic+=Length[2];}
        int base=Nbasis*(ia+Length[0]*(ib+Length[1]*ic));
        array<complex<double>,3> F={};
        for(int a=0;a<Nbasis;a++){
            complex<double> phase=BasisPhase[0][h*Nbasis+a]*BasisPhase[1][k*Nbasis+a]
                                 *BasisPhase[2][l*Nbasis+a];
            for(int m=0;m<3;m++){F[m]+=phase*Fourier[base+a][m];}
        }
        for(int m=0;m<3;m++){
            double intensity=norm(F[m])/Nsites;
            double &mean=Mean[t][p][m];
            if(count==1){mean=intensity;}
            else{mean+=(intensity-mean)/count;}
        }
    }
}

void StaticStructureFactor::Write(int set, int t, double temperature, int count){
    ostringstream name;
    name<<"StaticStructureFactor_Set"<<set<<"_Ti"<<t<<"_T"<<fixed<<setprecision(10)<<temperature<<".txt";
    ofstream out(name.str().c_str());
    if(!out){throw runtime_error("Cannot write "+name.str());}
    out<<setprecision(15)<<"# set "<<set<<" temperature_index "<<t<<" T "<<temperature
       <<" samples "<<count<<" sites "<<Nsites<<"\n"
       <<"# H K L S_total Sxx Syy Szz\n";
    size_t p=0;
    for(int l=0;l<Points[2];l++){
        for(int k=0;k<Points[1];k++){
            for(int h=0;h<Points[0];h++){
                const auto &s=Mean[t][p++];
                out<<double(First[0]+h)/Length[0]<<" "<<double(First[1]+k)/Length[1]<<" "
                   <<double(First[2]+l)/Length[2]<<" "<<s[0]+s[1]+s[2]<<" "
                   <<s[0]<<" "<<s[1]<<" "<<s[2]<<"\n";
            }
        }
    }
    out.close();
    if(!out){throw runtime_error("Failed to finish "+name.str());}
}
#endif
