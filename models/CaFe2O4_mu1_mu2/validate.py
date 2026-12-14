#!/usr/bin/env python3
"""Check CaFe2O4 topology, PDF energy identities and short MC runs in temporary directories."""
from collections import Counter
import cmath
import csv
import json
import math
from pathlib import Path
import subprocess
import tempfile

import generate_inputs as model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# PDF p.6, equations (23)-(30); order J,J11,J22,J1b,J2b,mu1,mu2. E0 is omitted.
COEFFICIENTS = {
    "A": [-16, 4, 4, 4, 4, -4, -4],
    "B": [-16, -4, -4, 4, 4, -4, -4],
    "C": [8, 0, 4, 4, 4, -4, -4],
    "D": [0, 0, 4, -4, 4, -4, -4],
    "X": [16, 4, 4, 4, 4, 0, 0],
    "G": [0, 0, 0, -4, -4, -4, -4],
    "F": [16, 4, 4, 4, 4, -4, -4],
    "Y": [0, 4, 4, 4, 4, 0, -4],
}


def run(command, cwd):
    result = subprocess.run([str(item) for item in command], cwd=cwd, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError(f"Command failed: {command}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def modified_config(original, path, changes):
    lines = original.splitlines()
    for key, value in changes.items():
        lines = [line for line in lines if line.partition("=")[0].strip() != key]
        lines.append(f"{key}={value}")
    path.write_text("\n".join(lines)+"\n")


def directions(p, state):
    spins = []
    for ic in range(p["Lc"]):
        for ib in range(p["Lb"]):
            for ia in range(p["La"]):
                for alpha in range(1, 9):
                    family1 = alpha in model.FAMILY1
                    sign = 1
                    if state == "A":
                        sign = [1,-1,1,-1,-1,1,-1,1][alpha-1]
                    elif state == "B":
                        sign = [1,-1,1,-1,1,-1,1,-1][alpha-1]
                    elif state == "C":
                        sign = -1 if alpha == 1 else 1
                    elif state == "D":
                        sign = (-1)**ib if family1 else 1
                    elif state == "G":
                        sign = (-1)**ib
                    if state == "X" or (state == "Y" and family1):
                        spins.append((1,0,0))
                    else:
                        spins.append((0,0,sign))
    return spins


def check_generated(directory, p, engine_checker):
    cells=p["La"]*p["Lb"]*p["Lc"]
    tags=list(model.data_rows(directory/"SiteTags.dat"))
    assert len(tags)==8*cells
    assert [int(row[0]) for row in tags]==list(range(8*cells))
    assert all(row[1]=="O3" and float(row[2])==p["S"] for row in tags)
    terms={name:list(model.data_rows(directory/("H_"+name+".dat"))) for name in model.COUPLINGS}
    for family in [1,2]:
        name="mu"+str(family)
        assert len(terms[name])==4*cells
        for row in terms[name]:
            assert row[:2]==["1","Sz2"]
            alpha=int(row[2])%8+1
            assert (alpha in model.FAMILY1)==(family==1)
            assert float(row[3])==-p[name]
    distances={"J":(3.4,4.0),"J11":(3.1,3.4),"J22":(3.05,3.1),"J1b":(3.0239,3.0241),"J2b":(3.0239,3.0241)}
    all_bonds=list(model.data_rows(directory/"Bonds.dat"))
    for row in all_bonds:
        lo,hi=distances[row[2]]
        assert lo<float(row[8])<hi
    if all(p["Boundary_"+axis]=="PBC" for axis in "abc"):
        assert len(all_bonds)==32*cells
        degree=Counter()
        for row in all_bonds:
            degree[int(row[0])]+=1
            degree[int(row[1])]+=1
        assert set(degree.values())=={8}
        for name in model.COUPLINGS[:5]:
            assert len(terms[name])==(16 if name=="J" else 4)*cells*3
        if min(p["La"],p["Lb"],p["Lc"])>=3:
            pairs=[tuple(sorted((int(row[0]),int(row[1])))) for row in all_bonds]
            assert len(set(pairs))==len(pairs), "Duplicated/reversed exchange bonds"
        # Even Lb is required for the PDF's period-two D/G configurations.
        if p["Lb"]%2==0:
            expected_lines=[]
            for state, coefficients in COEFFICIENTS.items():
                spins=directions(p,state)
                for name, expected in zip(model.COUPLINGS,coefficients):
                    # Remove the coefficient to test each interaction family separately, including zero couplings.
                    total=0
                    for row in terms[name]:
                        if name.startswith("mu"):
                            total-=spins[int(row[2])][2]**2
                        else:
                            component={"Sx":0,"Sy":1,"Sz":2}[row[1]]
                            assert row[0]=="2" and row[1]==row[2]
                            total+=spins[int(row[3])][component]*spins[int(row[4])][component]
                    assert total==expected*cells, (state,name,total,expected*cells)
                energy=p["S"]**2*sum(coef*p[name] for coef,name in zip(coefficients,model.COUPLINGS))
                expected_lines.append(f"{state} {energy:.17g}")
            (directory/"reference_energies.dat").write_text("\n".join(expected_lines)+"\n")
            print(run([engine_checker,"input.inp"],directory),end="")
    else:
        # Every unwrapped target of an open-boundary bond must remain in range.
        for row in all_bonds:
            cell=int(row[0])//8
            ia=cell%p["La"]; ib=(cell//p["La"])%p["Lb"]; ic=cell//(p["La"]*p["Lb"])
            target=[ia+int(row[5]),ib+int(row[6]),ic+int(row[7])]
            for k,axis in enumerate("abc"):
                if p["Boundary_"+axis]=="OBC":
                    assert 0<=target[k]<p["L"+axis]
    # Short MC run: all original production inputs remain untouched.
    log=run([ROOT/"MC_CP2","input.inp"],directory)
    rows=list(model.data_rows(directory/"Thermodynamics.txt"))
    temperatures=p["Temperatures"]
    assert [float(row[2]) for row in rows]==temperatures
    sets, replicas, interval = p["Replica_Info"]
    assert f"Replica_Info={sets} {replicas} {interval}" in (directory/"input.inp").read_text().splitlines()
    assert [(int(row[0]),int(row[1])) for row in rows]==[(i,j) for i in range(sets) for j in range(replicas)]
    assert log.count("Accepted swaps")==sets*(replicas-1)
    # Check every set and temperature, including PTMC after replica exchanges.
    for row in rows:
        name=f"StaticStructureFactor_Set{row[0]}_Ti{row[1]}_T{float(row[2]):.10f}.txt"
        spectrum=list(model.data_rows(directory/name))
        origin=[float(r[3]) for r in spectrum if r[:3]==["0","0","0"]]
        assert len(origin)==1 and math.isclose(origin[0],8*cells*float(row[10]),abs_tol=1e-9)
    assert all(int(float(row[3]))==3 for row in rows)
    assert all(math.isfinite(float(value)) for row in rows for value in row)
    assert not list(directory.glob("Real_space_corr*"))


def check_structure_factor(config, directory):
    # Keep all three measured snapshots for an independent real-space sum.
    model.generate(config, directory, overrides={
        "La":"2", "Lb":"3", "Lc":"2", "Replica_Info":"2 1 10", "Temperatures":"1.25 0.4",
        "StructureFactor_Range":"-1 1 -1 1 -4 4", "SavingMicroscopicStates":"1", "NoOfMicroscopicStates":"3"})
    path=directory/"Coordinates.dat"
    coords=list(model.data_rows(path))
    # Change one basis offset in every cell. IDs, not row order, must identify sites.
    for row in coords:
        if row[4]=="2":
            row[6]=str(float(row[6])+0.04)
            row[9]=str(float(row[6])*model.LATTICE[0])
    path.write_text("".join(" ".join(row)+"\n" for row in reversed(coords)))
    run([ROOT/"MC_CP2","input.inp"],directory)
    xyz=[tuple(map(float,row[6:9])) for row in coords]
    expected={(h/2,k/3,l/2) for h in range(-2,3) for k in range(-3,4) for l in range(-8,9)}
    error=0.0
    for index in range(2):
        states=[]
        for file in directory.glob(f"MicrostateNo_*_LocalObs_TemperatureSet{index}TemperatureValue*.txt"):
            states.append([[float(r[j]) for j in (1,3,5)] for r in model.data_rows(file)])
        assert len(states)==3
        file,=directory.glob(f"StaticStructureFactor_Set{index}_Ti0_*.txt")
        points=set()
        for row in model.data_rows(file):
            h,k,l,total,sx,sy,sz=map(float,row)
            q=(h,round(k*3)/3,l)
            assert abs(q[1]-k)<1e-12 and q not in points
            points.add(q)
            phase=[cmath.exp(2j*math.pi*(h*x+k*y+l*z)) for x,y,z in xyz]
            for m,actual in enumerate((sx,sy,sz)):
                value=0.0
                for spins in states:
                    value+=abs(sum(f*s[m] for f,s in zip(phase,spins)))**2
                error=max(error,abs(actual-value/(len(states)*len(xyz))))
            assert abs(total-sx-sy-sz)<1e-9
        assert points==expected
    assert error<1e-9, error
    print(f"PASS: direct Fourier sum at all {len(expected)} points, two temperatures, max error {error:.3g}")


def main():
    run(["make","MC_CP2"],ROOT)
    original=(HERE/"model_parameters.inp").read_text()
    with tempfile.TemporaryDirectory(prefix="cafe2o4-check-") as temp:
        work=Path(temp)
        checker=work/"validate_engine"
        run(["g++","-std=c++11","-O2","-fopenmp","-I",ROOT,HERE/"validate_engine.cpp","-o",checker],HERE)
        cases=[
            ("requested_4x4x4", {"La":4,"Lb":4,"Lc":4}),
            ("noncubic_S_2_5", {"La":3,"Lb":2,"Lc":5,"S":2.5,"J":-0.37,"J11":0.19,"J22":-0.43,"J1b":0.31,"J2b":-0.23,"mu1":0.11,"mu2":-0.07}),
            ("equal_anisotropy_PTMC", {"La":2,"Lb":4,"Lc":3,"mu1":0.12,"mu2":0.12,
                                       "Replica_Info":"1 4 7","Parallel_Mode":"replicas","Temperatures":"0.2 0.5 1.0 2.0"}),
            ("odd_periodic_sites", {"La":3,"Lb":3,"Lc":3,"Parallel_Mode":"sites"}),
            ("open_boundaries", {"La":3,"Lb":4,"Lc":2,"Boundary_a":"OBC","Boundary_b":"OBC","Boundary_c":"OBC","Parallel_Mode":"sites"}),
        ]
        common={"MaxMCsweeps":40,"Last_n_sweeps_for_measurement":3,"Measurement_after_each_m_sweeps":5,
                "EnergyCheckGap":1,"ProgressGap":10,"SavingMicroscopicStates":0,"Correlation_Mode":"none",
                "Replica_Info":"4 1 10","Temperatures":"2.0 1.0 0.5 0.2","NProcessors":4,
                "StructureFactor_Range":"-1 1 -1 1 -4 4"}
        # Generate from the command line, then reproduce the same model using its saved settings.
        config = work / "cli_base.inp"
        modified_config(original, config, common)
        check_structure_factor(config, work/"structure_factor")
        assert model.read_parameters(config)["Replica_Info"] == (4, 1, 10)
        for info in ("3 1 10", "4 0 10", "4 1", "4 1 0"):
            try:
                model.read_parameters(config, {"Replica_Info": info})
                raise AssertionError("Invalid Replica_Info accepted: " + info)
            except ValueError as error:
                assert "Replica_Info" in str(error)
        print("PASS: template temperature counts and invalid Replica_Info checks")
        directory = work / "custom"
        run(["python3", HERE/"generate_inputs.py", "--config", config, "--output", directory,
             "--size", 5, 6, 3, "--S", 2.5, "--J", -0.6, "--J11", 0, "--J22", 0.33,
             "--J1b", 0.14, "--J2b", -0.07, "--mu1=-2e-3", "--mu2", 0.1,
             "--boundaries", "PBC", "PBC", "PBC", "--temperatures", 0.9, 0.4,
             "--set", "RandomSeed=37", "--set", "NProcessors=2"], work)
        saved = directory / "parameters_used.inp"
        p = model.read_parameters(saved)
        assert [p[key] for key in model.COUPLINGS] == [-0.6, 0, 0.33, 0.14, -0.07, -0.002, 0.1]
        assert p["S"] == 2.5 and p["Temperatures"] == [0.9, 0.4]
        assert p["Replica_Info"] == (2, 1, 10)
        assert p["NProcessors"] == 2 and p["RandomSeed"] == 37
        summary = json.loads((directory / "model_summary.json").read_text())
        assert summary["shape_cells"] == [5, 6, 3] and summary["number_of_sites"] == 720
        replay = work / "replay"
        model.generate(saved, replay)
        for file in directory.iterdir():
            assert file.read_bytes() == (replay/file.name).read_bytes(), file.name
        check_generated(directory, p, checker)
        print("PASS: custom CLI settings, exact regeneration and 5x6x3 MC run")

        # With one open cell along b there are no same-site b exchanges.
        thin = work / "thin"
        run(["python3", HERE/"generate_inputs.py", "--config", config, "--output", thin,
             "--La", 3, "--Lb", 1, "--Lc", 5, "--boundaries", "PBC", "OBC", "PBC",
             "--temperatures", 0.7], work)
        summary = json.loads((thin / "model_summary.json").read_text())
        assert summary["counts"]["J1b"] == summary["counts"]["J2b"] == 0
        assert summary["exchange_bonds"] == 15*(7+1+1+3)  # shifts with db=0
        check_generated(thin, model.read_parameters(thin/"parameters_used.inp"), checker)
        print("PASS: mixed boundaries, one-cell thickness and single temperature")

        for name,changes in cases:
            config=work/(name+".inp")
            modified_config(original,config,{**common,**changes})
            directory=work/name
            model.generate(config,directory)
            check_generated(directory,model.read_parameters(config),checker)
            print("PASS:",name)
        # A run directory must never be silently overwritten by regenerated parameters.
        try:
            model.generate(config,directory,force=True)
            raise AssertionError("Expected refusal to overwrite simulation results")
        except ValueError as error:
            assert "simulation results" in str(error)
        # Exercise the exact launcher users will run, with a short temporary schedule.
        launch_config=work/"launcher.inp"
        modified_config(original,launch_config,{**common,"La":4,"Lb":4,"Lc":4,"SavingMicroscopicStates":1,
                        "NoOfMicroscopicStates":2,"Temperatures":"2.0 1.0 0.5 0.2 0.1 0.01","Replica_Info":"6 1 10"})
        launch_dir=work/"launcher_run"
        run(["bash",HERE/"run.sh",launch_dir,launch_config],HERE)
        assert (launch_dir/"run.log").is_file()
        assert (launch_dir/"MC_CP2").is_file()
        with (launch_dir/"Snapshot_order_parameters.csv").open() as stream:
            rows=list(csv.DictReader(stream))
        settings=(launch_dir/"input.inp").read_text().splitlines()
        assert "Cooling=3" in settings and "Replica_Info=6 1 10" in settings
        assert "Replica_Temperatures=2.0 1.0 0.5 0.2 0.1 0.01" in settings
        assert len(rows)==12
        for index in range(6):
            assert sum(f"TemperatureSet{index}TemperatureValue" in row["snapshot"] for row in rows)==2
        assert all(math.isfinite(float(row[key])) for row in rows for key in row if key!="snapshot")
        print("PASS: run launcher, saved input/executable and snapshot postprocessing")

        # Known A/B/G/FM snapshots independently test the analysis normalizations.
        analysis_config=work/"analysis.inp"
        modified_config(original,analysis_config,{**common,"La":2,"Lb":2,"Lc":2,"S":2.5})
        analysis_dir=work/"analysis"
        model.generate(analysis_config,analysis_dir)
        ap=model.read_parameters(analysis_config)
        for number,state in enumerate(["A","B","G","F"]):
            rows=[]
            for site,spin in enumerate(directions(ap,state)):
                sx,sy,sz=[v*ap["S"] for v in spin]
                rows.append(" ".join(map(str,[site,sx,0,sy,0,sz,0,sx*sx,0,sy*sy,0,sz*sz,0])))
            (analysis_dir/f"MicrostateNo_{number}_LocalObs_known_{state}.txt").write_text("\n".join(rows)+"\n")
        run(["python3",HERE/"analyze_snapshots.py",analysis_dir],HERE)
        with (analysis_dir/"Snapshot_order_parameters.csv").open() as stream:
            rows=list(csv.DictReader(stream))
        for row,key in zip(rows,["abs_m_A","abs_m_B","abs_m_G","abs_m_FM"]):
            assert abs(float(row[key])-1)<1e-12
            assert abs(float(row["family1_mean_Sz2_over_S2"])-1)<1e-12
            assert abs(float(row["family2_mean_Sz2_over_S2"])-1)<1e-12
        print("PASS: exact A/B/G/FM order-parameter normalizations")
    print("PASS: all model, engine, launcher and analysis checks")


if __name__=="__main__":
    main()
