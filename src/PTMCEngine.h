#ifndef PTMCENGINE_H
#define PTMCENGINE_H
#include "ParametersEngine.h"
#include "StaticStructureFactor.h"
#include "tensor_type.h"
#include <array>
#include <algorithm>
#include <random>
#include <cmath>
#include <iomanip>
#ifdef _OPENMP
#include <omp.h>
#endif
#define PI acos(-1.0)

class PTMCEngine {
public:
    PTMCEngine(Parameters &Parameters__, mt19937_64 &Generator1__)
        : Parameters_(Parameters__), Generator1_(Generator1__), ns_(Parameters_.ns) {}

    void InitializeEngine();
    void Tag_Sites();
    void Create_Connections_wrt_site();
    void Create_Site_Colors();
    void Update_LocalOprs(int site, int Ti);
    void FieldThrow(int site, int Ti, int rng);
    double Attempt_Update(int site, int Ti, double beta, int rng);
    void Sweep_Replica(int Ti, double beta);
    double random1(int rng);
    double Get_Local_Energy(int site, int Ti);
    double Calculate_TotalE(int Ti);
    complex<double> Connection_Energy(int conn, int Ti);
    complex<double> GetLocalOprExp(string opr_str, int site, int Ti);
    int Operator_Number(string name);
    void RUN_MC();
    void Initialize_Correlations();
    void Measure_Correlations(int Ti, int count);
    void Write_Correlations(int set, double temperature);
    void Write_Microstate(int Ti, int set, int number, double temperature);

    // Keep the existing, separate square-lattice ansatz utility.
    complex<double> GetLocalOprExpAnsatz(string opr_str, int Site, string StateType);
    double Calculate_TotalE_Ansatz(string StateType);
    void Run_Ansatz(string StateType);

    enum { OP_SX, OP_SY, OP_SZ, OP_SP, OP_SM, OP_SX2, OP_SY2, OP_SZ2,
           OP_ISY, OP_QYZ, OP_IQYZ, OP_QXZ, OP_D1, OP_D2, OP_D3, N_OPRS };
    Parameters &Parameters_;
    mt19937_64 &Generator1_; // Used only for replica exchanges, outside parallel loops.
    const int ns_;
    int N_temperature_slices, N_replica_sets;
    double WindowSize;
    Mat_1_string SiteTags;
    Mat_1_doub SiteSpinVal;
    Mat_2_doub theta_O3, phi_O3;
    Mat_2_doub theta1_, theta2_, phi1_, phi2_, phi3_;
    Mat_2_doub TemperatureReplicaSets;
    vector<mt19937_64> Generators;

    // Parse each interaction once. A site's list contains indices into these arrays.
    vector<size_t> ConnectionStart;
    Mat_1_int ConnectionSites, ConnectionOprs;
    Mat_1_doub ConnectionValue;
    Mat_2_int SiteConnections, ColorSites;
    vector<vector<array<complex<double>,N_OPRS>>> LocalOprValues;
    Mat_1_doub ReplicaEnergy;

    // No dense N x N allocation unless explicitly requested.
    Mat_1_int PairSite1, PairSite2;
    Mat_1_doub SS_Mean, SS_M2, Tau_Mean, Tau_M2;
};

double PTMCEngine::random1(int rng){
    uniform_real_distribution<double> distribution(0.0,1.0);
    return distribution(Generators[rng]);
}

int PTMCEngine::Operator_Number(string name){
    const string names[N_OPRS]={"Sx","Sy","Sz","Sp","Sm","Sx2","Sy2","Sz2",
                                "iSy","Qyz","iQyz","Qxz","d1","d2","d3"};
    for(int k=0;k<N_OPRS;k++){if(name==names[k]){return k;}}
    throw invalid_argument("Unknown local operator: "+name);
}

void PTMCEngine::Tag_Sites(){
    SiteTags.assign(ns_,"");
    SiteSpinVal.resize(ns_);
    ifstream input(Parameters_.File_SiteTags.c_str());
    if(!input){throw runtime_error("Cannot open site tags: "+Parameters_.File_SiteTags);}
    string line;
    int count=0;
    while(getline(input,line)){
        line=line.substr(0,line.find('#'));
        if(line.find_first_not_of(" \t\r")==string::npos){continue;}
        stringstream row(line);
        int site; string tag,extra; double spin;
        if(!(row>>site>>tag>>spin) || (row>>extra) || site<0 || site>=ns_ ||
           !isfinite(spin) || spin<=0){throw invalid_argument("Invalid site-tag row: "+line);}
        if(!SiteTags[site].empty()){throw invalid_argument("Duplicate site tag");}
        if(tag!="O3" && tag!="O2" && tag!="CP2"){throw invalid_argument("Site tag must be O3, O2, or CP2");}
        SiteTags[site]=tag;
        SiteSpinVal[site]=spin;
        count++;
    }
    if(count!=ns_){throw invalid_argument("Site-tag count does not match Nsites");}
}

void PTMCEngine::Create_Connections_wrt_site(){
    Tag_Sites();
    ConnectionStart.assign(1,0);
    ConnectionSites.clear(); ConnectionOprs.clear(); ConnectionValue.clear();
    SiteConnections.assign(ns_,Mat_1_int());
    for(size_t f=0;f<Parameters_.Connections.size();f++){
        for(size_t row=0;row<Parameters_.Connections[f].size();row++){
            stringstream input(Parameters_.Connections[f][row]);
            int count; string name,extra;
            if(!(input>>count) || count<=0){throw invalid_argument("Invalid interaction length");}
            Mat_1_int oprs(count),sites(count);
            for(int k=0;k<count;k++){
                if(!(input>>name)){throw invalid_argument("Missing interaction operator");}
                oprs[k]=Operator_Number(name);
            }
            for(int k=0;k<count;k++){
                if(!(input>>sites[k]) || sites[k]<0 || sites[k]>=ns_){throw invalid_argument("Interaction site outside [0,Nsites)");}
                if(SiteTags[sites[k]]!="CP2" && oprs[k]>OP_SZ2){
                    throw invalid_argument("Operator not supported for O3/O2 site");
                }
            }
            double value;
            if(!(input>>value) || !isfinite(value) || (input>>extra)){throw invalid_argument("Invalid interaction coefficient");}
            if(value==0){continue;}
            int conn=int(ConnectionValue.size());
            ConnectionValue.push_back(value);
            for(int k=0;k<count;k++){
                ConnectionSites.push_back(sites[k]);
                ConnectionOprs.push_back(oprs[k]);
                // Repeated sites in a term contribute only once to its local energy.
                bool present=false;
                for(int j=0;j<k;j++){if(sites[j]==sites[k]){present=true;}}
                if(!present){SiteConnections[sites[k]].push_back(conn);}
            }
            ConnectionStart.push_back(ConnectionSites.size());
        }
    }
    if(Parameters_.Parallel_Mode=="sites"){Create_Site_Colors();}
    cout<<"Interaction terms = "<<ConnectionValue.size()<<endl;
}

void PTMCEngine::Create_Site_Colors(){
    // Sites sharing any interaction must have different colors, including multi-site terms.
    // This also handles odd periodic lengths, longer-range bonds, and irregular lattices.
    Mat_1_int colors(ns_,-1),used(ns_,-1);
    ColorSites.clear();
    for(int site=0;site<ns_;site++){
        for(size_t k=0;k<SiteConnections[site].size();k++){
            int conn=SiteConnections[site][k];
            for(size_t j=ConnectionStart[conn];j<ConnectionStart[conn+1];j++){
                int color=colors[ConnectionSites[j]];
                if(color>=0){used[color]=site;}
            }
        }
        int color=0;
        while(used[color]==site){color++;}
        colors[site]=color;
        if(color==int(ColorSites.size())){ColorSites.push_back(Mat_1_int());}
        ColorSites[color].push_back(site);
    }
    cout<<"Independent site groups = "<<ColorSites.size()<<endl;
}

void PTMCEngine::InitializeEngine(){
    N_temperature_slices=Parameters_.N_temperature_slices;
    N_replica_sets=Parameters_.N_replica_sets;
    TemperatureReplicaSets=Parameters_.TemperatureReplicaSets;
    WindowSize=Parameters_.WindowSize;
    Generators.resize(N_temperature_slices+Parameters_.NProcessors);
    for(size_t k=0;k<Generators.size();k++){
        seed_seq seed{unsigned(Parameters_.RandomSeed),unsigned(k),0x9e3779b9u};
        Generators[k].seed(seed);
    }
    theta_O3.assign(N_temperature_slices,Mat_1_doub(ns_,0));
    phi_O3=theta_O3;
    theta1_=theta_O3; theta2_=theta_O3;
    phi1_=theta_O3; phi2_=theta_O3; phi3_=theta_O3;
    LocalOprValues.resize(N_temperature_slices);
    ReplicaEnergy.resize(N_temperature_slices);
    for(int Ti=0;Ti<N_temperature_slices;Ti++){
        LocalOprValues[Ti].resize(ns_);
        for(int site=0;site<ns_;site++){
            if(SiteTags[site]=="CP2"){
                theta1_[Ti][site]=random1(Ti);
                theta2_[Ti][site]=random1(Ti);
                phi1_[Ti][site]=2*PI*random1(Ti);
                phi2_[Ti][site]=2*PI*random1(Ti);
                phi3_[Ti][site]=0.5*PI;
            }
            else{
                theta_O3[Ti][site]=(SiteTags[site]=="O3") ? acos(2*random1(Ti)-1) : 0.5*PI;
                phi_O3[Ti][site]=2*PI*random1(Ti);
            }
            Update_LocalOprs(site,Ti);
        }
        ReplicaEnergy[Ti]=Calculate_TotalE(Ti);
    }
}

void PTMCEngine::Update_LocalOprs(int site, int Ti){
    array<complex<double>,N_OPRS> &v=LocalOprValues[Ti][site];
    v.fill(zero_complex);
    if(SiteTags[site]=="CP2"){
        double r=sqrt(theta2_[Ti][site]);
        double a=sqrt(r*theta1_[Ti][site]);
        double b=sqrt(r*(1-theta1_[Ti][site]));
        double c=sqrt(1-r);
        complex<double> x(a*sin(phi1_[Ti][site]),a*cos(phi1_[Ti][site]));
        complex<double> y(b*sin(phi2_[Ti][site]),b*cos(phi2_[Ti][site]));
        complex<double> z(c*sin(phi3_[Ti][site]),c*cos(phi3_[Ti][site]));
        v[OP_D1]=x; v[OP_D2]=y; v[OP_D3]=z;
        v[OP_SX]=iota_complex*(y*conj(z)-z*conj(y));
        v[OP_SY]=iota_complex*(z*conj(x)-x*conj(z));
        v[OP_SZ]=iota_complex*(x*conj(y)-y*conj(x));
        v[OP_SX2]=1-norm(x); v[OP_SY2]=1-norm(y); v[OP_SZ2]=1-norm(z);
        v[OP_ISY]=iota_complex*v[OP_SY];
        v[OP_QYZ]=-(conj(y)*z+conj(z)*y);
        v[OP_IQYZ]=iota_complex*v[OP_QYZ];
        v[OP_QXZ]=-(conj(x)*z+conj(z)*x);
    }
    else{
        double transverse=SiteSpinVal[site]*sin(theta_O3[Ti][site]);
        double sx=transverse*cos(phi_O3[Ti][site]);
        double sy=transverse*sin(phi_O3[Ti][site]);
        double sz=SiteSpinVal[site]*cos(theta_O3[Ti][site]);
        v[OP_SX]=sx; v[OP_SY]=sy; v[OP_SZ]=sz;
        v[OP_SX2]=sx*sx; v[OP_SY2]=sy*sy; v[OP_SZ2]=sz*sz;
    }
    v[OP_SP]=v[OP_SX]+iota_complex*v[OP_SY];
    v[OP_SM]=v[OP_SX]-iota_complex*v[OP_SY];
}

complex<double> PTMCEngine::GetLocalOprExp(string name, int site, int Ti){
    return LocalOprValues[Ti][site][Operator_Number(name)];
}

complex<double> PTMCEngine::Connection_Energy(int conn, int Ti){
    complex<double> energy=ConnectionValue[conn];
    for(size_t k=ConnectionStart[conn];k<ConnectionStart[conn+1];k++){
        energy*=LocalOprValues[Ti][ConnectionSites[k]][ConnectionOprs[k]];
    }
    return energy;
}

double PTMCEngine::Get_Local_Energy(int site, int Ti){
    complex<double> energy=0;
    for(size_t k=0;k<SiteConnections[site].size();k++){
        energy+=Connection_Energy(SiteConnections[site][k],Ti);
    }
    return energy.real();
}

double PTMCEngine::Calculate_TotalE(int Ti){
    complex<double> energy=0;
    double scale=0;
    for(size_t k=0;k<ConnectionValue.size();k++){
        complex<double> term=Connection_Energy(int(k),Ti);
        energy+=term; scale+=abs(term);
    }
    if(!isfinite(energy.real()) || !isfinite(energy.imag()) || abs(energy.imag())>1e-10*(1+scale)){
        throw runtime_error("Hamiltonian energy is not finite and real; check interaction terms");
    }
    return energy.real();
}

void PTMCEngine::FieldThrow(int site, int Ti, int rng){
    if(SiteTags[site]=="CP2"){
        // Retain the uniform Marsaglia coordinates and the fixed overall phase.
        theta1_[Ti][site]+=WindowSize*(random1(rng)-0.5);
        theta2_[Ti][site]+=WindowSize*(random1(rng)-0.5);
        theta1_[Ti][site]-=floor(theta1_[Ti][site]);
        theta2_[Ti][site]-=floor(theta2_[Ti][site]);
        phi1_[Ti][site]+=2*PI*WindowSize*(random1(rng)-0.5);
        phi2_[Ti][site]+=2*PI*WindowSize*(random1(rng)-0.5);
        phi1_[Ti][site]-=2*PI*floor(phi1_[Ti][site]/(2*PI));
        phi2_[Ti][site]-=2*PI*floor(phi2_[Ti][site]/(2*PI));
    }
    else if(SiteTags[site]=="O3"){
        // A uniform spherical cap around the old direction: symmetric in solid angle.
        // No sin(theta_new)/sin(theta_old) factor or pole singularity is needed.
        double phi=phi_O3[Ti][site];
        double ct=LocalOprValues[Ti][site][OP_SZ].real()/SiteSpinVal[site];
        ct=max(-1.0,min(1.0,ct));
        double st=sqrt(max(0.0,1-ct*ct));
        double ca=1-2*WindowSize*WindowSize*random1(rng);
        double sa=sqrt(max(0.0,1-ca*ca));
        double angle=2*PI*random1(rng);
        double u=sa*cos(angle), v=sa*sin(angle);
        double cp=cos(phi), sp=sin(phi);
        double x=ca*st*cp+u*ct*cp-v*sp;
        double y=ca*st*sp+u*ct*sp+v*cp;
        double z=ca*ct-u*st;
        theta_O3[Ti][site]=acos(max(-1.0,min(1.0,z)));
        phi_O3[Ti][site]=atan2(y,x);
        if(phi_O3[Ti][site]<0){phi_O3[Ti][site]+=2*PI;}
    }
    else{
        phi_O3[Ti][site]+=2*PI*WindowSize*(random1(rng)-0.5);
        phi_O3[Ti][site]-=2*PI*floor(phi_O3[Ti][site]/(2*PI));
    }
}

double PTMCEngine::Attempt_Update(int site, int Ti, double beta, int rng){
    double old_energy=Get_Local_Energy(site,Ti);
    array<complex<double>,N_OPRS> saved_oprs=LocalOprValues[Ti][site];
    double saved[4]={0,0,0,0};
    if(SiteTags[site]=="CP2"){
        saved[0]=theta1_[Ti][site]; saved[1]=theta2_[Ti][site];
        saved[2]=phi1_[Ti][site]; saved[3]=phi2_[Ti][site];
    }
    else{saved[0]=theta_O3[Ti][site]; saved[1]=phi_O3[Ti][site];}
    FieldThrow(site,Ti,rng);
    Update_LocalOprs(site,Ti);
    double delta=Get_Local_Energy(site,Ti)-old_energy;
    double exponent=-beta*delta;
    double probability;
    if(Parameters_.Metropolis_Algorithm){probability=(exponent>=0) ? 1.0 : exp(exponent);}
    else{
        // Original two-state logistic acceptance, evaluated without overflow.
        probability=(exponent>=0) ? 1.0/(1.0+exp(-exponent)) : exp(exponent)/(1.0+exp(exponent));
    }
    if(random1(rng)<probability){return delta;}
    LocalOprValues[Ti][site]=saved_oprs;
    if(SiteTags[site]=="CP2"){
        theta1_[Ti][site]=saved[0]; theta2_[Ti][site]=saved[1];
        phi1_[Ti][site]=saved[2]; phi2_[Ti][site]=saved[3];
    }
    else{theta_O3[Ti][site]=saved[0]; phi_O3[Ti][site]=saved[1];}
    return 0;
}

void PTMCEngine::Sweep_Replica(int Ti, double beta){
    double delta=0;
    if(Parameters_.Parallel_Mode=="sites"){
        // One thread team per sweep, with a barrier between independent groups.
#ifdef _OPENMP
#pragma omp parallel num_threads(Parameters_.NProcessors) reduction(+:delta)
#endif
        {
            int thread=0;
#ifdef _OPENMP
            thread=omp_get_thread_num();
#endif
            for(size_t color=0;color<ColorSites.size();color++){
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for(size_t k=0;k<ColorSites[color].size();k++){
                    delta+=Attempt_Update(ColorSites[color][k],Ti,beta,N_temperature_slices+thread);
                }
            }
        }
    }
    else{
        for(int site=0;site<ns_;site++){delta+=Attempt_Update(site,Ti,beta,Ti);}
    }
    ReplicaEnergy[Ti]+=delta;
}

void PTMCEngine::Initialize_Correlations(){
    PairSite1.clear(); PairSite2.clear();
    size_t count=0;
    if(Parameters_.Correlation_Mode=="full"){
        count=size_t(ns_)*size_t(ns_);
        cout<<"Full correlation storage: "<<4.0*sizeof(double)*count/(1024*1024)<<" MiB"<<endl;
    }
    if(Parameters_.Correlation_Mode=="pairs"){
        ifstream input(Parameters_.File_CorrelationPairs.c_str());
        if(!input){throw runtime_error("Cannot open File_CorrelationPairs");}
        string line;
        while(getline(input,line)){
            line=line.substr(0,line.find('#'));
            if(line.find_first_not_of(" \t\r")==string::npos){continue;}
            stringstream row(line); int i,j; string extra;
            if(!(row>>i>>j) || (row>>extra) || i<0 || j<0 || i>=ns_ || j>=ns_){
                throw invalid_argument("Invalid correlation pair: "+line);
            }
            PairSite1.push_back(i); PairSite2.push_back(j);
        }
        count=PairSite1.size();
    }
    SS_Mean.assign(count,0); SS_M2.assign(count,0);
    Tau_Mean.assign(count,0); Tau_M2.assign(count,0);
}

void PTMCEngine::Measure_Correlations(int Ti, int count){
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(Parameters_.NProcessors) if(SS_Mean.size()>4096)
#endif
    for(size_t k=0;k<SS_Mean.size();k++){
        int i,j;
        if(Parameters_.Correlation_Mode=="full"){i=int(k/ns_); j=int(k%ns_);}
        else{i=PairSite1[k]; j=PairSite2[k];}
        const array<complex<double>,N_OPRS> &a=LocalOprValues[Ti][i];
        const array<complex<double>,N_OPRS> &b=LocalOprValues[Ti][j];
        double ss=a[OP_SX].real()*b[OP_SX].real()+a[OP_SY].real()*b[OP_SY].real()+a[OP_SZ].real()*b[OP_SZ].real();
        double tau=0.25*(a[OP_SX2]-a[OP_SY2]).real()*(b[OP_SX2]-b[OP_SY2]).real();
        double diff=ss-SS_Mean[k];
        SS_Mean[k]+=diff/count;
        SS_M2[k]+=diff*(ss-SS_Mean[k]);
        diff=tau-Tau_Mean[k];
        Tau_Mean[k]+=diff/count;
        Tau_M2[k]+=diff*(tau-Tau_Mean[k]);
    }
}

void PTMCEngine::Write_Correlations(int set, double temperature){
    if(Parameters_.Correlation_Mode=="none"){return;}
    char temp_char[50];
    snprintf(temp_char,sizeof(temp_char),"%.10f",temperature);
    string filename="Real_space_corr"+to_string(set)+"TemperatureValue"+string(temp_char)+".txt";
    ofstream output(filename.c_str());
    if(!output){throw runtime_error("Cannot write "+filename);}
    output<<setprecision(12)<<"#i j <SS(i,j)> sd(SS(i,j)) <TzTz(i,j)> sd(TzTz(i,j))\n";
    for(size_t k=0;k<SS_Mean.size();k++){
        int i,j;
        if(Parameters_.Correlation_Mode=="full"){i=int(k/ns_); j=int(k%ns_);}
        else{i=PairSite1[k]; j=PairSite2[k];}
        output<<i<<" "<<j<<" "<<SS_Mean[k]<<" "<<sqrt(max(0.0,SS_M2[k]/Parameters_.Last_n_sweeps_for_measurement))
              <<" "<<Tau_Mean[k]<<" "<<sqrt(max(0.0,Tau_M2[k]/Parameters_.Last_n_sweeps_for_measurement))<<"\n";
    }
}

void PTMCEngine::Write_Microstate(int Ti, int set, int number, double temperature){
    char temp_char[50];
    snprintf(temp_char,sizeof(temp_char),"%.10f",temperature);
    string suffix="TemperatureSet"+to_string(set)+"TemperatureValue"+string(temp_char)+".txt";
    ofstream output(("MicrostateNo_"+to_string(number)+"_LocalObs_"+suffix).c_str());
    ofstream angles(("MicrostateNo_"+to_string(number)+"_ThetaPhi_"+suffix).c_str());
    if(!output || !angles){throw runtime_error("Cannot write microstate");}
    output<<setprecision(12)<<"#site Sx_re Sx_im Sy_re Sy_im Sz_re Sz_im Sx2_re Sx2_im Sy2_re Sy2_im Sz2_re Sz2_im [d1_re d1_im d2_re d2_im d3_re d3_im for CP2]\n";
    angles<<setprecision(12)<<"#O3/O2: site theta phi momentsize; CP2: site u v phi1 phi2 phi3\n";
    for(int site=0;site<ns_;site++){
        output<<site;
        const int oprs[9]={OP_SX,OP_SY,OP_SZ,OP_SX2,OP_SY2,OP_SZ2,OP_D1,OP_D2,OP_D3};
        int count=(SiteTags[site]=="CP2") ? 9 : 6;
        for(int k=0;k<count;k++){
            complex<double> value=LocalOprValues[Ti][site][oprs[k]];
            output<<" "<<value.real()<<" "<<value.imag();
        }
        output<<"\n";
        if(SiteTags[site]=="CP2"){
            angles<<site<<" "<<theta1_[Ti][site]<<" "<<theta2_[Ti][site]<<" "<<phi1_[Ti][site]<<" "<<phi2_[Ti][site]<<" "<<phi3_[Ti][site]<<"\n";
        }
        else{angles<<site<<" "<<theta_O3[Ti][site]<<" "<<phi_O3[Ti][site]<<" "<<SiteSpinVal[site]<<"\n";}
    }
}

void PTMCEngine::RUN_MC(){
    StaticStructureFactor Sq;
    bool measure_Sq=!Parameters_.File_Coordinates.empty();
    if(measure_Sq){
        Sq.Initialize(Parameters_.File_Coordinates,Parameters_.StructureFactor_Range,
                      ns_,N_temperature_slices,Parameters_.NProcessors);
    }
    Initialize_Correlations();
    ofstream exchanges("ReplicaExchange.txt");
    if(!exchanges){throw runtime_error("Cannot write ReplicaExchange.txt");}
    exchanges<<"#set sweep replica_at_temperature_index_0 ...\n";
    ofstream stats("Thermodynamics.txt");
    if(!stats){throw runtime_error("Cannot write Thermodynamics.txt");}
    stats<<setprecision(14)<<"#set temperature_index T samples E_per_site Cv_per_site Mx_per_site My_per_site Mz_per_site <|M|>/N <M^2>/N^2\n";
    int samples=Parameters_.Last_n_sweeps_for_measurement;
    int gap=Parameters_.Measurement_after_each_m_sweeps+1;
    int first_measurement=Parameters_.IterMax-1-(samples-1)*gap;
    uniform_real_distribution<double> swap_random(0,1);

    for(int set=0;set<N_replica_sets;set++){
        // permutation[t] is the configuration currently at temperature index t.
        Mat_1_int permutation(N_temperature_slices),temperature_index(N_temperature_slices);
        Mat_1_int swaps(max(0,N_temperature_slices-1),0);
        for(int Ti=0;Ti<N_temperature_slices;Ti++){permutation[Ti]=Ti; temperature_index[Ti]=Ti;}
        Mat_1_doub Emean(N_temperature_slices,0),E_M2(N_temperature_slices,0);
        Mat_1_doub Mx(N_temperature_slices,0),My(N_temperature_slices,0),Mz(N_temperature_slices,0);
        Mat_1_doub Mabs(N_temperature_slices,0),M2(N_temperature_slices,0);
        fill(SS_Mean.begin(),SS_Mean.end(),0); fill(SS_M2.begin(),SS_M2.end(),0);
        fill(Tau_Mean.begin(),Tau_Mean.end(),0); fill(Tau_M2.begin(),Tau_M2.end(),0);
        int count=0,MicrostatesPrinted=0,swap_parity=0;
        for(int sweep=0;sweep<Parameters_.IterMax;sweep++){
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(Parameters_.NProcessors) if(Parameters_.Parallel_Mode=="replicas" && N_temperature_slices>1)
#endif
            for(int Ti=0;Ti<N_temperature_slices;Ti++){
                double T=TemperatureReplicaSets[set][temperature_index[Ti]];
                Sweep_Replica(Ti,1.0/(Parameters_.Boltzman_constant*T));
            }

            if(Parameters_.EnergyCheckGap>0 && (sweep+1)%Parameters_.EnergyCheckGap==0){
                for(int Ti=0;Ti<N_temperature_slices;Ti++){
                    double exact=Calculate_TotalE(Ti);
                    double tolerance=1e-9*(1.0+abs(exact)+ns_);
                    if(abs(exact-ReplicaEnergy[Ti])>tolerance){throw runtime_error("Incremental energy check failed");}
                    ReplicaEnergy[Ti]=exact; // Remove accumulated roundoff.
                }
            }
            if(N_temperature_slices>1 && (sweep+1)%Parameters_.SwappingSweepGap==0){
                for(int t=swap_parity;t<N_temperature_slices-1;t+=2){
                    int i=permutation[t],j=permutation[t+1];
                    double Bi=1.0/(Parameters_.Boltzman_constant*TemperatureReplicaSets[set][t]);
                    double Bj=1.0/(Parameters_.Boltzman_constant*TemperatureReplicaSets[set][t+1]);
                    double exponent=(Bi-Bj)*(ReplicaEnergy[i]-ReplicaEnergy[j]);
                    double probability=(exponent>=0) ? 1.0 : exp(exponent);
                    if(swap_random(Generator1_)<probability){
                        swap(permutation[t],permutation[t+1]);
                        temperature_index[i]=t+1; temperature_index[j]=t;
                        swaps[t]++;
                    }
                }
                swap_parity=1-swap_parity;
            }
            if(Parameters_.ProgressGap>0 && (sweep+1)%Parameters_.ProgressGap==0){
                cout<<"Set "<<set<<", sweep "<<sweep+1<<", E/N = "<<ReplicaEnergy[permutation[0]]/ns_<<endl;
                exchanges<<set<<" "<<sweep+1;
                for(int t=0;t<N_temperature_slices;t++){exchanges<<" "<<permutation[t];}
                exchanges<<"\n";
            }
            if(sweep>=first_measurement && (sweep-first_measurement)%gap==0){
                count++;
                for(int t=0;t<N_temperature_slices;t++){
                    int Ti=permutation[t];
                    double E=ReplicaEnergy[Ti],diff=E-Emean[t];
                    Emean[t]+=diff/count;
                    E_M2[t]+=diff*(E-Emean[t]);
                    double mx=0,my=0,mz=0;
                    for(int site=0;site<ns_;site++){
                        mx+=LocalOprValues[Ti][site][OP_SX].real();
                        my+=LocalOprValues[Ti][site][OP_SY].real();
                        mz+=LocalOprValues[Ti][site][OP_SZ].real();
                        if(measure_Sq){
                            Sq.Spins[site]={{LocalOprValues[Ti][site][OP_SX].real(),
                                             LocalOprValues[Ti][site][OP_SY].real(),
                                             LocalOprValues[Ti][site][OP_SZ].real()}};
                        }
                    }
                    // Ti is the walker currently assigned to temperature index t.
                    if(measure_Sq){Sq.Measure(t,count);}
                    mx/=ns_; my/=ns_; mz/=ns_;
                    double m2=mx*mx+my*my+mz*mz;
                    Mx[t]+=(mx-Mx[t])/count; My[t]+=(my-My[t])/count; Mz[t]+=(mz-Mz[t])/count;
                    Mabs[t]+=(sqrt(m2)-Mabs[t])/count; M2[t]+=(m2-M2[t])/count;
                }
                // Preserve the original convention: pair correlations and snapshots at ladder index 0.
                Measure_Correlations(permutation[0],count);
                if(Parameters_.Saving_Microscopic_States && MicrostatesPrinted<Parameters_.No_Of_Microscopic_States){
                    Write_Microstate(permutation[0],set,MicrostatesPrinted,TemperatureReplicaSets[set][0]);
                    MicrostatesPrinted++;
                }
            }
        }
        for(int t=0;t<N_temperature_slices;t++){
            double T=TemperatureReplicaSets[set][t];
            if(measure_Sq){Sq.Write(set,t,T,count);}
            double Cv=(E_M2[t]/count)/(Parameters_.Boltzman_constant*T*T*ns_);
            stats<<set<<" "<<t<<" "<<T<<" "<<count<<" "<<Emean[t]/ns_<<" "<<Cv
                 <<" "<<Mx[t]<<" "<<My[t]<<" "<<Mz[t]<<" "<<Mabs[t]<<" "<<M2[t]<<"\n";
        }
        Write_Correlations(set,TemperatureReplicaSets[set][0]);
        for(size_t t=0;t<swaps.size();t++){cout<<"Accepted swaps "<<t<<" "<<t+1<<" : "<<swaps[t]<<endl;}
        // Check the final energy even when the periodic diagnostic is disabled.
        for(int Ti=0;Ti<N_temperature_slices;Ti++){
            double exact=Calculate_TotalE(Ti);
            if(abs(exact-ReplicaEnergy[Ti])>1e-9*(1+abs(exact)+ns_)){throw runtime_error("Final energy check failed");}
            ReplicaEnergy[Ti]=exact;
        }
    }
}

double PTMCEngine::Calculate_TotalE_Ansatz(string StateType){
    const string names[N_OPRS]={"Sx","Sy","Sz","Sp","Sm","Sx2","Sy2","Sz2",
                                "iSy","Qyz","iQyz","Qxz","d1","d2","d3"};
    complex<double> energy=0;
    for(size_t conn=0;conn<ConnectionValue.size();conn++){
        complex<double> term=ConnectionValue[conn];
        for(size_t k=ConnectionStart[conn];k<ConnectionStart[conn+1];k++){
            term*=GetLocalOprExpAnsatz(names[ConnectionOprs[k]],ConnectionSites[k],StateType);
        }
        energy+=term;
    }
    if(abs(energy.imag())>1e-8*(1+abs(energy.real()))){throw runtime_error("Complex ansatz energy");}
    return energy.real();
}

complex<double> PTMCEngine::GetLocalOprExpAnsatz(string opr_str, int Site, string StateType){

    complex<double> value;

    double x1=0, x2=0, y1=0, y2=0, z1=0, z2=0;
    complex<double> x_,y_,z_;

    if(StateType=="AFM_AFQ"){

        //Assuming square lattice of S and L
        int sitex, sitey;
        int lx;
        lx=int(sqrt(0.5*ns_)+0.5);

        if(Site<(ns_/2)){
            sitex = Site%lx;
            sitey = Site/lx;
        }
        else{
            sitex = (Site - (ns_/2))%lx;
            sitey = (Site - (ns_/2))/lx;
        }

        string SiteType;
        if(Site<(ns_/2)){
            SiteType="S_";
        }
        else{
            SiteType="L_";
        }
        if((sitex+sitey)%2==0){
            SiteType +="A";
        }
        else{
            SiteType +="B";
        }


        if(SiteType=="S_A"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="S_B"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=-1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_A"){
            x1=1.0; x2=0.0;
            y1=0.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_B"){
            x1=0.0; x2=0.0;
            y1=1.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else{
            cout<<"SiteType not allowed in this Ansatz"<<endl;
            assert(false);
        }

    }


    if(StateType=="AFM_FQ"){

        //Assuming square lattice of S and L
        int sitex, sitey;
        int lx;
        lx=int(sqrt(0.5*ns_)+0.5);

        if(Site<(ns_/2)){
            sitex = Site%lx;
            sitey = Site/lx;
        }
        else{
            sitex = (Site - (ns_/2))%lx;
            sitey = (Site - (ns_/2))/lx;
        }

        string SiteType;
        if(Site<(ns_/2)){
            SiteType="S_";
        }
        else{
            SiteType="L_";
        }
        if((sitex+sitey)%2==0){
            SiteType +="A";
        }
        else{
            SiteType +="B";
        }


        if(SiteType=="S_A"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="S_B"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=-1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_A"){
            x1=1.0; x2=0.0;
            y1=0.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_B"){
            // x1=0.0; x2=0.0;
            // y1=1.0; y2=0.0;
            // z1=0.0;z2=0.0;
            x1=1.0; x2=0.0;
            y1=0.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else{
            cout<<"SiteType not allowed in this Ansatz"<<endl;
            assert(false);
        }

    }

    if(StateType=="FM_AFQ"){

        //Assuming square lattice of S and L
        int sitex, sitey;
        int lx;
        lx=int(sqrt(0.5*ns_)+0.5);

        if(Site<(ns_/2)){
            sitex = Site%lx;
            sitey = Site/lx;
        }
        else{
            sitex = (Site - (ns_/2))%lx;
            sitey = (Site - (ns_/2))/lx;
        }

        string SiteType;
        if(Site<(ns_/2)){
            SiteType="S_";
        }
        else{
            SiteType="L_";
        }
        if((sitex+sitey)%2==0){
            SiteType +="A";
        }
        else{
            SiteType +="B";
        }


        if(SiteType=="S_A"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="S_B"){
            // x1=1.0/sqrt(2.0); x2=0.0;
            // y1=0.0; y2=-1.0/sqrt(2.0);
            // z1=0.0;z2=0.0;
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_A"){
            x1=1.0; x2=0.0;
            y1=0.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_B"){
            x1=0.0; x2=0.0;
            y1=1.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else{
            cout<<"SiteType not allowed in this Ansatz"<<endl;
            assert(false);
        }

    }

    if(StateType=="FM_FQ"){

        //Assuming square lattice of S and L
        int sitex, sitey;
        int lx;
        lx=int(sqrt(0.5*ns_)+0.5);

        if(Site<(ns_/2)){
            sitex = Site%lx;
            sitey = Site/lx;
        }
        else{
            sitex = (Site - (ns_/2))%lx;
            sitey = (Site - (ns_/2))/lx;
        }

        string SiteType;
        if(Site<(ns_/2)){
            SiteType="S_";
        }
        else{
            SiteType="L_";
        }
        if((sitex+sitey)%2==0){
            SiteType +="A";
        }
        else{
            SiteType +="B";
        }


        if(SiteType=="S_A"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="S_B"){
            // x1=1.0/sqrt(2.0); x2=0.0;
            // y1=0.0; y2=-1.0/sqrt(2.0);
            // z1=0.0;z2=0.0;
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_A"){
            x1=1.0; x2=0.0;
            y1=0.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_B"){
            // x1=0.0; x2=0.0;
            // y1=1.0; y2=0.0;
            // z1=0.0;z2=0.0;
            x1=1.0; x2=0.0;
            y1=0.0; y2=0.0;
            z1=0.0;z2=0.0;
        }
        else{
            cout<<"SiteType not allowed in this Ansatz"<<endl;
            assert(false);
        }

    }

    if(StateType=="FM_AFQ_pZmXY"){

        //Assuming square lattice of S and L
        int sitex, sitey;
        int lx;
        lx=int(sqrt(0.5*ns_)+0.5);

        if(Site<(ns_/2)){
            sitex = Site%lx;
            sitey = Site/lx;
        }
        else{
            sitex = (Site - (ns_/2))%lx;
            sitey = (Site - (ns_/2))/lx;
        }

        string SiteType;
        if(Site<(ns_/2)){
            SiteType="S_";
        }
        else{
            SiteType="L_";
        }
        if((sitex+sitey)%2==0){
            SiteType +="A";
        }
        else{
            SiteType +="B";
        }


        if(SiteType=="S_A"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="S_B"){
            // x1=1.0/sqrt(2.0); x2=0.0;
            // y1=0.0; y2=-1.0/sqrt(2.0);
            // z1=0.0;z2=0.0;
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=0.0; y2=1.0/sqrt(2.0);
            z1=0.0;z2=0.0;
        }
        else if(SiteType=="L_A"){
            x1=0.0; x2=0.0;
            y1=0.0; y2=0.0;
            z1=1.0;z2=0.0;
        }
        else if(SiteType=="L_B"){
            x1=1.0/sqrt(2.0); x2=0.0;
            y1=1.0/sqrt(2.0); y2=0.0;
            z1=0.0;z2=0.0;
        }
        else{
            cout<<"SiteType not allowed in this Ansatz"<<endl;
            assert(false);
        }

    }



    x_=complex<double>(x1,x2);
    y_=complex<double>(y1,y2);
    z_=complex<double>(z1,z2);

    if(opr_str == "d1"){
        value = x_;
    }
    if(opr_str == "d2"){
        value = y_;
    }
    if(opr_str == "d3"){
        value = z_;
    }
    if(opr_str == "Sz"){
        value = iota_complex*( x_*conj(y_) - y_*conj(x_) );
    }
    if(opr_str == "Sx"){
        value = iota_complex*( y_*conj(z_) - z_*conj(y_) );
    }
    if(opr_str == "Sy"){
        value = iota_complex*( z_*conj(x_) - x_*conj(z_) );
    }
    if(opr_str == "Sp"){
        value = iota_complex*( y_*conj(z_) - z_*conj(y_) ) - 1.0*( z_*conj(x_) - x_*conj(z_) );
    }
    if(opr_str == "Sm"){
        value = iota_complex*( y_*conj(z_) - z_*conj(y_) ) + 1.0*( z_*conj(x_) - x_*conj(z_) );
    }
    if(opr_str == "iSy"){
        value = -1.0*( z_*conj(x_) - x_*conj(z_) );
    }
    if(opr_str == "Sz2"){
        value = 1.0 - abs(z_)*abs(z_);
    }
    if(opr_str == "Sx2"){
        value = 1.0 - abs(x_)*abs(x_);
    }
    if(opr_str == "Sy2"){
        value = 1.0 - abs(y_)*abs(y_);
    }
    if(opr_str == "Qyz"){
        value = -1.0*(conj(y_)*z_ + conj(z_)*y_);
    }
    if(opr_str == "iQyz"){
        value = -1.0*iota_complex*(conj(y_)*z_ + conj(z_)*y_);
    }
    if(opr_str == "Qxz"){
        value = -1.0*(conj(x_)*z_ + conj(z_)*x_);
    }


    return value;

}




void PTMCEngine::Run_Ansatz(string StateType){
    int side=int(sqrt(ns_/2.0)+0.5);
    if(side<=0 || 2LL*side*side!=ns_){
        throw invalid_argument("EnergyAnsatz requires two equal square sublattices (Nsites=2*L*L)");
    }


    cout<<"Energy "<<StateType<<" = "<<Calculate_TotalE_Ansatz(StateType)<<endl;


    string ObsOutFile_str="MicrostateLocalObs_Ansatz_"+StateType+".txt";
    ofstream ObsOutFile(ObsOutFile_str.c_str());
    ObsOutFile<<"#site Sx Sy Sz Sx2 Sy2 Sz2  d1  d2  d3"<<endl;
    for(int site=0;site<ns_;site++){
        ObsOutFile<<site<<setw(15)<<GetLocalOprExpAnsatz("Sx", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("Sx", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("Sy", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("Sy", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("Sz", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("Sz", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("Sx2", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("Sx2", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("Sy2", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("Sy2", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("Sz2", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("Sz2", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("d1", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("d1", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("d2", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("d2", site, StateType).imag()<<setw(15)
        <<GetLocalOprExpAnsatz("d3", site, StateType).real()<<setw(15)<<GetLocalOprExpAnsatz("d3", site, StateType).imag()
        <<endl;
    }

}


#endif // PTMCENGINE_H
