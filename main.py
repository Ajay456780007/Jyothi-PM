from Sub_Functions.Analysis import Analysis
from Sub_Functions.Plot import ALL_GRAPH_PLOT
from Sub_Functions.Read_data import read_and_preprocess_data
from Sub_Functions.ED_ANALYSIS import open_popup

Data = ["Zea_mays","Solanum_pennellii"]  # List of dataset names  to be passed to the entire program

VVV = open_popup("Do you need complete Execution?")  # THis is the point which asks the user if they want to continue with full execution or not.

if VVV == "Yes":  # if execution is true then the code will execute

    for i in range(len(Data)):  # This is the loop over the

        # read_and_preprocess_data(data=Data[i])  # This line reads,preprocess and stores the data

        TP = Analysis(Data[i])  # This line creates an object of Analysis class and also passes the data as an argument

        # TP.TP_Analysis()  # This line calls TP_Analysis and performs

        TP.PERF_Analysis_With_smote()  # This line calls Performance_Analysis and performs

        TP.PERF_Analysis_Without_Smote()  # This line performs the Performance Analysis without smote

        TP.KF_Analysis()  # This line performs the KF Analysis

        PL = ALL_GRAPH_PLOT()  # This line creates an object of Plot_Results class

        PL.GRAPH_RESULT(Data[i], plot=False)  # This line calls AnalysisResult and plots the results


else:  # if execution is false then the code will not execute

    Data = ["Zea_mays", "Solanum_pennellii"]  # List of data to be analyzed

    for i in range(len(Data)):  # This loop will iterate through the list of data to be analyzed

        PL = ALL_GRAPH_PLOT()  # this line creates an instances of the class PLot_Results

        PL.GRAPH_RESULT(Data[i],
                        plot=False)  # Here the results are plotted and the visualised and after visualisation it is saved in a png format

# PYTHON VERSION USED 3.10
