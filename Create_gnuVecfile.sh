
for Temp in 0.0010000000
do
for x in {0..47}
do
for y in {0..47}
do
site=$(echo "${x} + 48*${y}" | bc -l)
val=$(grep "^${site} " MicrostateLocalObs_TemperatureSet0TemperatureValue${Temp}.txt)
echo "${x}   ${y}   ${val}" 
done
echo ""
done > MS48x48_Temp${Temp}.txt

echo "Temp  = ${Temp}  done"
done

