#ifndef Parameters_class
#define Parameters_class
#include "tensor_type.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cmath>
#include <limits>

class Parameters {
public:
    int ns, IterMax, RandomSeed, NProcessors;
    double Boltzman_constant;
    bool Metropolis_Algorithm, PTMC, Saving_Microscopic_States;
    bool Read_Seed_from_file_;
    int No_Of_Microscopic_States;
    int N_replica_sets, N_temperature_slices, SwappingSweepGap;
    int Last_n_sweeps_for_measurement, Measurement_after_each_m_sweeps;
    int EnergyCheckGap, ProgressGap;
    double WindowSize;
    string File_SiteTags, Seed_file_name_;
    string Parallel_Mode, Correlation_Mode, File_CorrelationPairs;
    string File_Coordinates, StructureFactor_Range;
    Mat_1_string ConnectionFiles;
    Mat_2_string Connections;
    Mat_2_doub TemperatureReplicaSets;

    void Initialize(string inputfile_);
    string matchstring2(string file, string match);
    double matchstring(string file, string match);
    int ReadInt(string file, string key, int default_value, bool required=false);
};

// Read exact keys, allowing whitespace and trailing comments.
string Parameters::matchstring2(string file, string match){
    ifstream input(file.c_str());
    if(!input){throw runtime_error("Cannot open input file: " + file);}
    string line, answer;
    while(getline(input,line)){
        line = line.substr(0,line.find('#'));
        size_t equal = line.find('=');
        if(equal==string::npos){continue;}
        string key=line.substr(0,equal);
        size_t first=key.find_first_not_of(" \t\r");
        if(first==string::npos){continue;}
        key=key.substr(first,key.find_last_not_of(" \t\r")-first+1);
        if(key!=match){continue;}
        answer=line.substr(equal+1);
        first=answer.find_first_not_of(" \t\r");
        if(first==string::npos){answer.clear();}
        else{answer=answer.substr(first,answer.find_last_not_of(" \t\r")-first+1);}
    }
    return answer;
}

double Parameters::matchstring(string file, string match){
    string value=matchstring2(file,match), extra;
    stringstream input(value);
    double number;
    if(!(input>>number) || !isfinite(number) || (input>>extra)){
        throw invalid_argument("Missing or invalid input: " + match);
    }
    return number;
}

int Parameters::ReadInt(string file, string key, int default_value, bool required){
    string value=matchstring2(file,key);
    if(value.empty() && !required){return default_value;}
    double number=matchstring(file,key);
    if(number!=floor(number) || number<numeric_limits<int>::min() || number>numeric_limits<int>::max()){
        throw invalid_argument("Expected integer: " + key);
    }
    return int(number);
}

void Parameters::Initialize(string inputfile_){
    ns=ReadInt(inputfile_,"Nsites",0,true);
    IterMax=ReadInt(inputfile_,"MaxMCsweeps",0,true);
    RandomSeed=ReadInt(inputfile_,"RandomSeed",1);
    NProcessors=ReadInt(inputfile_,"NProcessors",1);
    Boltzman_constant=matchstring(inputfile_,"Boltzman_constant");
    int metropolis=ReadInt(inputfile_,"Metropolis_Algo",1);
    int save=ReadInt(inputfile_,"SavingMicroscopicStates",0);
    int read_seed=ReadInt(inputfile_,"Read_Seed_from_file",0);
    if((metropolis!=0 && metropolis!=1) || (save!=0 && save!=1) || (read_seed!=0 && read_seed!=1)){
        throw invalid_argument("Boolean input values must be 0 or 1");
    }
    Metropolis_Algorithm=(metropolis==1);
    Saving_Microscopic_States=(save==1);
    Read_Seed_from_file_=(read_seed==1);
    Seed_file_name_=matchstring2(inputfile_,"Seed_file_name");
    // The old engine accepted this flag but never read the state. Do not silently ignore it.
    if(Read_Seed_from_file_){throw invalid_argument("Read_Seed_from_file is not implemented; use 0");}
    No_Of_Microscopic_States=ReadInt(inputfile_,"NoOfMicroscopicStates",0);
    Last_n_sweeps_for_measurement=ReadInt(inputfile_,"Last_n_sweeps_for_measurement",0,true);
    Measurement_after_each_m_sweeps=ReadInt(inputfile_,"Measurement_after_each_m_sweeps",0);
    EnergyCheckGap=ReadInt(inputfile_,"EnergyCheckGap",1000);
    ProgressGap=ReadInt(inputfile_,"ProgressGap",1000);
    WindowSize=0.2;
    if(!matchstring2(inputfile_,"WindowSize").empty()){WindowSize=matchstring(inputfile_,"WindowSize");}
    Parallel_Mode=matchstring2(inputfile_,"Parallel_Mode");
    if(Parallel_Mode.empty()){Parallel_Mode="replicas";}
    Correlation_Mode=matchstring2(inputfile_,"Correlation_Mode");
    if(Correlation_Mode.empty()){Correlation_Mode="none";}
    File_CorrelationPairs=matchstring2(inputfile_,"File_CorrelationPairs");
    File_Coordinates=matchstring2(inputfile_,"File_Coordinates");
    StructureFactor_Range=matchstring2(inputfile_,"StructureFactor_Range");
    if(!StructureFactor_Range.empty() && File_Coordinates.empty()){
        throw invalid_argument("StructureFactor_Range requires File_Coordinates");
    }
    if(Parallel_Mode!="serial" && Parallel_Mode!="replicas" && Parallel_Mode!="sites"){
        throw invalid_argument("Parallel_Mode must be serial, replicas, or sites");
    }
    if(Correlation_Mode!="none" && Correlation_Mode!="full" && Correlation_Mode!="pairs"){
        throw invalid_argument("Correlation_Mode must be none, full, or pairs");
    }
    if(ns<=0 || IterMax<=0 || NProcessors<=0 || Boltzman_constant<=0 ||
       WindowSize<=0 || WindowSize>1 || Last_n_sweeps_for_measurement<=0 ||
       Measurement_after_each_m_sweeps<0 || Measurement_after_each_m_sweeps>=IterMax || No_Of_Microscopic_States<0 || EnergyCheckGap<0 || ProgressGap<0){
        throw invalid_argument("Invalid size, temperature scale, sweep count, or WindowSize (0 < WindowSize <= 1)");
    }
    long long measurement_span=1LL+(Last_n_sweeps_for_measurement-1LL)*(Measurement_after_each_m_sweeps+1LL);
    if(measurement_span>IterMax){throw invalid_argument("Measurement window exceeds MaxMCsweeps");}

    int cooling=ReadInt(inputfile_,"Cooling",3);
    PTMC=(cooling==3);
    SwappingSweepGap=50;
    if(PTMC){
        stringstream info(matchstring2(inputfile_,"Replica_Info"));
        string extra;
        if(!(info>>N_replica_sets>>N_temperature_slices>>SwappingSweepGap) || (info>>extra) ||
           N_replica_sets<=0 || N_temperature_slices<=0 || SwappingSweepGap<=0){
            throw invalid_argument("Invalid Replica_Info");
        }
        TemperatureReplicaSets.assign(N_replica_sets,Mat_1_doub(N_temperature_slices));
        stringstream temps(matchstring2(inputfile_,"Replica_Temperatures"));
        for(int set=0;set<N_replica_sets;set++){
            for(int Ti=0;Ti<N_temperature_slices;Ti++){
                if(!(temps>>TemperatureReplicaSets[set][Ti])){throw invalid_argument("Too few Replica_Temperatures");}
            }
        }
        if(temps>>extra){throw invalid_argument("Too many Replica_Temperatures");}
    }
    else{
        Mat_1_doub temperatures;
        if(cooling==0){temperatures.push_back(matchstring(inputfile_,"Temperature"));}
        else if(cooling==1){
            double Tmin=matchstring(inputfile_,"Temperature_min");
            double Tmax=matchstring(inputfile_,"Temperature_max");
            double dT=matchstring(inputfile_,"dTemperature");
            if(Tmin<=0 || Tmax<Tmin || dT<=0 || (Tmax-Tmin)/dT>1000000){throw invalid_argument("Invalid cooling range");}
            int count=int((Tmax-Tmin)/dT+1.0e-9)+1;
            for(int k=0;k<count;k++){temperatures.push_back(Tmax-k*dT);}
        }
        else if(cooling==2){
            stringstream temps(matchstring2(inputfile_,"Temperature_Values"));
            int count; string extra;
            if(!(temps>>count) || count<=0){throw invalid_argument("Invalid Temperature_Values");}
            temperatures.resize(count);
            for(int k=0;k<count;k++){
                if(!(temps>>temperatures[k])){throw invalid_argument("Too few Temperature_Values");}
            }
            if(temps>>extra){throw invalid_argument("Too many Temperature_Values");}
        }
        else{throw invalid_argument("Cooling must be 0, 1, 2, or 3");}
        N_replica_sets=int(temperatures.size());
        N_temperature_slices=1;
        TemperatureReplicaSets.assign(N_replica_sets,Mat_1_doub(1));
        for(int set=0;set<N_replica_sets;set++){TemperatureReplicaSets[set][0]=temperatures[set];}
    }
    for(int set=0;set<N_replica_sets;set++){
        for(int Ti=0;Ti<N_temperature_slices;Ti++){
            double T=TemperatureReplicaSets[set][Ti];
            if(!isfinite(T) || T<=0){throw invalid_argument("Temperatures must be finite and positive");}
        }
    }

    File_SiteTags=matchstring2(inputfile_,"File_SiteTags");
    stringstream files(matchstring2(inputfile_,"GenericConnectionsFiles"));
    int count; string extra;
    if(!(files>>count) || count<0){throw invalid_argument("Invalid GenericConnectionsFiles");}
    ConnectionFiles.resize(count);
    Connections.resize(count);
    for(int f=0;f<count;f++){
        if(!(files>>ConnectionFiles[f])){throw invalid_argument("Missing connection filename");}
        ifstream input(ConnectionFiles[f].c_str());
        if(!input){throw runtime_error("Cannot open connections: "+ConnectionFiles[f]);}
        string line;
        while(getline(input,line)){
            line=line.substr(0,line.find('#'));
            if(line.find_first_not_of(" \t\r")!=string::npos){Connections[f].push_back(line);}
        }
    }
    if(files>>extra){throw invalid_argument("Too many connection filenames");}
    cout<<"Sites = "<<ns<<", replicas = "<<N_temperature_slices<<", parallel mode = "<<Parallel_Mode<<endl;
    cout<<"Correlation_Mode = "<<Correlation_Mode<<endl;
}
#endif
