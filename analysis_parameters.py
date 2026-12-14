#!/ascldap/users/smturbe/.conda/envs/smt_plt/bin/python

""" analysis_parameters.py
    This file contains shortcuts and functions
    to file paths to make the analysis code 
    cleaner and more versatile.
"""

# file paths to model output
SCREAM_DATA_DIR="/tscratch/smturbe/acme_scratch/flight"

# Case study day (20230411)
SCREAM_CASENAME_20230410_00UTC="smt_e3sm.CA32x32v1-20230410.c20260813"
SCREAM_FILENAME_20230410_00UTC = f"{SCREAM_DATA_DIR}/{SCREAM_CASENAME_20230410_00UTC}/run/{SCREAM_CASENAME_20230410_00UTC}.eamxx.INSTANT.nhours*.nc"

def get_scream_filename(date_str):
    """ Returns the filename for the given variable and datestring (case study)
    """
    if date_str=="20230410":
        filename=SCREAM_FILENAME_20230410_00UTC
    else:
        raise Exception(f"Case data not known: {date_str}")
    return filename

# ERA Reanalysis on pressure levels
# Dictionary for variable names (input model variable name and 
# gives era_var_name and era_data_var_name which are sometimes 
# different era_var_name is in the filename whereas 
# era_data_var_name is the variable name in the dataset
# Usage: era_var_name, era_data_var_name = ERA_VAR_NAMES["U"]
ERA_VAR_NAMES={
    "U":{"names":("U", "u"),"clims":(-30,30)},
    "V":{"names":("V","v"),"clims":(-30,30)},
    "z_mid":{"names":("Z","z"), "clims":(None, None)},
    "LW_flux_up_at_model_top":{"names":("ttr","ttr"), "clims":(80,310)},
    "qc":{"names":("qc","clwc"), "clims":(None, None)},
    "qi":{"names":("qi","ciwc"), "clims":(None, None)},
    "qv":{"names":("Q","q"), "clims":(None, None)},
    "IceWaterPath":{"names":("tciw", "tciw"), "clims":(None, None)},
    "LiqWaterPath":{"names":("tclw","tclw"), "clims":(None, None)},
    "VapWaterPath":{"names":("tcwv","tcwv"), "clims":(None, None)},
    "SW_flux_dn_at_model_top":{"names":("tisr", "tisr"), "clims":(None, None)},
    "T_mid":{"names":("T","t"), "clims":(None, None)},
    "SW_flux_net_at_model_top":{"names":("tsrc",""), "clims":(None, None)}, # SCREAM does not output this, must be calculated from up and down clear sky fluxes
    "SW_flux_net_at_model_top":{"names":("tsr",""), "clims":(None, None)}, # SCREAM does not output this, must be calculated from up and down fluxes
    "LW_flux_up_at_model_top_clearsky": {"names":("ttrc","ttrc"), "clims":(None, None)}, # SCREAM outputs LongwaveCloudForcing directly (this is not in SCREAM output files)
}

# ERA DATA DIR
ERA_DATA_DIR="/projects/cct/e3sm/validation_conditions/RawValidation"
def get_era_filename(varname, date_str, is_file_varname=False):
    """Returns the variable name and filename for the ERA5 renalaysis dataset"""
    if "-" not in date_str:
        date_str=date_str[:4]+"-"+date_str[4:6]+"-"+date_str[6:8]
    if is_file_varname:
        file_varname=varname
    else:
        file_varname=ERA_VAR_NAMES[varname]["names"][0]
    print(f"Returning ERA5 atm validation data filename for {file_varname}.\nNOTE: the variable in the dataset is called {(ERA_VAR_NAMES[varname]['names'][1])}")
    return ((ERA_VAR_NAMES[varname]['names'][1]), f"{ERA_DATA_DIR}/{date_str}/ERA5_validation.atm.{date_str[:6]}*.{file_varname}.nc")


# UM Model output (20230410)
# maps SCREAM var names to the equivalent UM var name
UM_VAR_DICT={"ni":"STASH_m01s00i078", "qi":"STASH_m01s00i393", "qc":"STASH_m01s00i392", 
             "z_mid":"TH_1_120_zsea_theta",
             "T_mid":"STASH_m01s16i004", "time":"T1HR", 
             "lev":"TH_1_120_eta_theta",
             "w":"STASH_m01s00i150", "qv":"STASH_m01s00i010",
             "lat":"latitude_t", "lon":"longitude_t",
             "U":"STASH_m01s00i002", "V":"STASH_m01s00i003",
             "p_mid":"STASH_m01s00i408"
            }
UM_PHYS_DYN_VARS={"mphys":["STASH_m01s00i012", "STASH_m01s00i078", "STASH_m01s00i079", "STASH_m01s00i254",
                           "STASH_m01s00i271", "STASH_m01s00i392", "STASH_m01s00i393", "STASH_m01s00i394",
                           "STASH_m01s00i395", "STASH_m01s00i396", "TH_1_120_zsea_theta","TH_1_120_C_theta",
                           "TH_1_120_model_level_number", "TH_1_120_eta_theta"],
                  "dyn":["STASH_m01s00i002", "STASH_m01s00i003", "STASH_m01s00i004", "STASH_m01s00i010",
                         "STASH_m01s00i150", "STASH_m01s00i408", "STASH_m01s16i004"]
                 }
def get_um_filename(scream_varname):
    """Returns the SCREAM equivalent variable name and filename for UM. 
    Returns a tuple of variable name, file name"""
    um_varname = UM_VAR_DICT[scream_varname]
    if um_varname in UM_PHYS_DYN_VARS["mphys"]:
        um_filename = "/tscratch/smturbe/um_model_output/20230410/umnsaa_mphys000.nc"
    else:
        um_filename = "/tscratch/smturbe/um_model_output/20230410/umnsaa_dyn000.nc"
    return (um_varname, um_filename)