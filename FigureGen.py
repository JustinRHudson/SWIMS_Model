'''
    This script generates the figures for the manuscript.
    This script assumes you have the pre-requisite data and have either run
    the script TimeSeriesMaker.py provided alongside this script or have the
    outputs of that script on hand which were distributed with this script.
'''

###### IMPORTS GO HERE ######
### STANDARD LIBRARIES ###
import glob
import math
import os
from PIL import Image
import warnings
warnings.filterwarnings('ignore')
### PUBLIC LIBRARIES ###
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import datetime as dt
from global_land_mask import globe
from matplotlib import patches
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from netCDF4 import Dataset
import numpy as np
import numpy.ma as ma
import pandas as pd
import scipy.stats as st
import xarray as xr
### PRIVATE LIBRARIES ###
import gsd_reprocess as gsr
import TimeSeriesMaker as tsm

###### DATA PATHS GO HERE ######
ausmi_file = './DATA/AUSMI_ERA5_850hPa_winds.nc'
cansipsv2_ausmi_file = 'PLACEHOLDER'
cansipsv2_dmi_east_file = 'PLACEHOLDER'
cansipsv2_dmi_west_file = 'PLACEHOLDER'
cansipsv2_n34_file = 'PLACEHOLDER'
cansipsv2_sst_clim_file = 'PLACEHOLDER'
cmems_sal_file = 'PLACEHOLDER'
cmems_u_file = 'PLACEHOLDER'
cmems_v_file = 'PLACEHOLDER'
db_file = './DATA/Supplemental_2.tsv'
dmi_file = './DATA/CC_CORRECTED_DMI.txt'
era5_10m_file = 'PLACEHOLDER'
n34_file = './DATA/N34_Index.txt'
oisstv2_file = 'PLACEHOLDER'
oisstv2_clim_file = 'PLACEHOLDER'
viirs_chla_file = 'PLACEHOLDER'
viirs_chla_clim_file = 'PLACEHOLDER'
worldview_dnb_imgs = './DATA/WORLDVIEW_IMS/'
wstms_file = 'PLACEHOLDER'

###### FIGURE 1 ######
def process_wstms_data_for_figure1():
    '''
        This function processes the WSTMS data to make figure 1 using the
        gsd_reprocess.py script providied alongside this one.

        Parameters:
            None
        
        Returns:
            None
    '''
    gsr.scale_factor = 40
    gsr.reprocess_image_and_save(wstms_file,'./DATA/')

    return None

def load_processed_wstms_data() -> tuple[np.ndarray]:
    '''
        Load pre-processed WSTMS data.

        Parameters:
            None

        Returns:
            wstms_lats (np.ndarray): Numpy array containing the latitude info
                for the WSTMS data
            wstms_lons (np.ndarray): Numpy array containing the longitude info
                for the WSTMS data
            wstms_data (np.ndarray): Numpy array containg the coarsened data
                from the WSTMS
    '''

    wstms_data = ma.getdata(np.load('./DATA/gsd_coarse.npy'))
    wstms_lats = ma.getdata(np.load('./DATA/gsd_lats.npy'))
    wstms_lons = ma.getdata(np.load('./DATA/gsd_lons.npy'))


    return wstms_lats,wstms_lons,wstms_data

def convert_dates(start_date_array:np.ndarray,end_date_array:np.ndarray) -> tuple[list]:
    '''
        Converts dates from the database into a list of datetime objects
        to make them more usable.

        Parameters:
            start_date_array (np.ndarray): Numpy array containing the start dates as strings
            end_date_array (np.ndarray): Numpy array containing the end dates as strings
        
        Returns:
            start_conv_dates (list): The start dates converted to datetime objects
            end_conv_dates (list): The end dates converted to datetime objects
    '''

    # fill in missing end dates with the start date
    missing_end_dates = np.where(end_date_array == '(?)')
    end_date_array[missing_end_dates] = start_date_array[missing_end_dates]

    # convert the dates
    start_conv_dates = [dt.datetime.strptime(d,"%m/%d/%Y") for d in start_date_array]
    end_conv_dates = [dt.datetime.strptime(d,'%m/%d/%Y') for d in end_date_array]

    return start_conv_dates,end_conv_dates

def string_parser(loc_string:str) -> list:
    '''
    Parses a location string and returns the degrees, minutes, and direction that make it up.
    If the location string is S or W it will be converted to negative
    
    Parameters:
        loc_string (str): The location of an entry in the database as a string extracted
            from the .tsv file

    Returns:
        loc_list (list): A list containing the location in terms of degrees, minutes,
            and the direction in terms of N, S, E, W identifiers
            
    '''
    
    #0 is the number of degrees
    #1 is the word 'deg'
    #2 is the number of minutes followed by a '
    #3 is the N,S,E,W signifier

    split_string = loc_string.split(' ')

    num_degrees = float(split_string[0])
    num_minutes = float(split_string[2][:-1]) #this takes out the ' to signify minutes
    dir_signifier = split_string[3]

    loc_list = [num_degrees,num_minutes,dir_signifier]

    return loc_list

def convert_minutes_to_degrees(num_minutes:float) -> float:
    '''
    Given a number of minutes convert that to the fraction of degrees it represents
    and then return that value as a float.

    Parameters:
        num_minutes (float): The number of minutes to convert
    
    Returns:
        degree_frac (float): The fraction of a degree the minutes represent
    '''

    if num_minutes >= 60:
        raise ValueError("Number of Minutes in a degree can't be greater than 60.")
    elif num_minutes < 0:
        raise ValueError("Can't have negative minutes in a degree.")

    return num_minutes/60.

def get_direction_sign(dir_signifier:str) -> int:
    '''
    Based on the direction (N,S,E,W) return +/- 1 to multiply final result by.
    '''

    if dir_signifier == 'W' or dir_signifier == 'S':
        return -1
    else:
        return 1
    
def get_loc_in_degrees(loc_string:str) -> float:
    '''
    Takes in the location string and returns the coordinate on earth as a decimal
    on the range -180 -> 180.
    '''
    parsed_string_list = string_parser(loc_string)
    minutes_in_decimal = convert_minutes_to_degrees(parsed_string_list[1])
    direction_sign = get_direction_sign(parsed_string_list[2])

    return direction_sign * (parsed_string_list[0]+minutes_in_decimal) 

def box_classify(box_bounds:list,acc_lats:list,acc_lons:list,acc_dates:list
                 )-> tuple[np.ndarray]:
    '''
    Given a box it determines if an account happens within that box, and if so
    returns the months of all the accounts that happen within the box

    Parameters:
        box_bounds (list): A list of coordinates bounding the box in the order
            of W,S,E,N
        acc_lats (list): The latitudes of the various accounts
        acc_lons (list): The longitudes of the various accounts
        add_dates (list): The dates of the various accounts

    Returns:
        box_dates (np.ndarray): Dates of all accounts w/in the box
        box_lats (np.ndarray): Latitudes of all accounts w/in the box
        box_lons (np.ndarray): Longitude of all accounts w/in the box
    '''
    box_dates = []
    box_lats = []
    box_lons = []
    #loop over the accounts
    for i in range(len(acc_lats)):
        #check if an account is within the bounds of the box
        if acc_lons[i] >= box_bounds[0] and acc_lons[i] <= box_bounds[2]:
            if acc_lats[i] >= box_bounds[1] and acc_lats[i] <= box_bounds[3]:
                box_dates.append(acc_dates[i])
                box_lats.append(acc_lats[i])
                box_lons.append(acc_lons[i])
    
    return np.array(box_lats),np.array(box_lons),np.array(box_dates)

def load_database_data_for_java(db_file_path:str) -> tuple[np.ndarray]:
    '''
        Loads data from the milky sea database of Hudson and Miller 2025 limited
        to an area around Java, Indonesia and returns the dates, lats, and lons
        of those observations.

        Parameters:
            db_file_path (str): The path to the database file

        Returns:
            data_lats (np.ndarray): Numpy array containing the latitudes
            data_lons (np.ndarray): Numpy array containing the longitudes
            data_dates (np.ndarray): Numpy array containing the dates
    '''

    #load in the database
    ms_df = pd.read_csv(db_file_path,sep = '\t')
    ms_start_dates = ms_df['Observation Start Date'].values
    ms_end_dates = ms_df['Observation End Date'].values
    ms_lons = ms_df['Approximate Lon'].values
    ms_lats = ms_df['Approximate Lat'].values

    #process the database data into a usable form
    ms_start_dates_conv,_ = convert_dates(ms_start_dates,ms_end_dates)
    ms_lons_conv = np.array([get_loc_in_degrees(msl) for msl in ms_lons])
    ms_lats_conv = np.array([get_loc_in_degrees(msl) for msl in ms_lats])

    #define the box for JAVA
    JAVA_BOX = [90,-20,120,-5] #west, south, east, north

    #use the box to subset data
    data_lats,data_lons,data_dates = box_classify(JAVA_BOX,ms_lats_conv,ms_lons_conv,ms_start_dates_conv)
    
    return data_lats,data_lons,data_dates

def make_figure_1(wstms_lats:np.ndarray,wstms_lons:np.ndarray,wstms_data:np.ndarray,
                    ms_lats:np.ndarray,ms_lons:np.ndarray,ms_dates:np.ndarray) -> None:
    '''
        This function takes in the data and then generates figure 1.

        Parameters:
            wstms_lats (np.ndarray): Latitude data for the WSTMS data
            wstms_lons (np.ndarray): Longitude data for the WSTMS data
            wstms_data (np.ndarray): The WSTMS data
            ms_lats (np.ndarray): Latitude data for the Milky Sea data
            ms_lons (np.ndarray): Longitude data for the Milky Sea data
            ms_dates (np.ndarray): The dates of Milky Sea observations

        Returns:
            None
    '''

    #make the figure
    fig = plt.figure(figsize = (12,8))
    #make the subplots
    ax0 = plt.subplot(2,2,1,projection = ccrs.PlateCarree())
    ax1 = plt.subplot(2,2,2,projection = ccrs.PlateCarree())
    ax2 = plt.subplot(2,2,3)
    ax3 = plt.subplot(2,2,4)

    #axis 0 is a map of the sightings near Java
    ax0.coastlines(color = 'k')
    ax0.add_feature(cfeature.LAND,facecolor = "#B2B2B2")
    ax0.scatter(ms_lons,ms_lats,color = "b",edgecolors = 'k',label = 'Milky Sea Sighting',alpha = 0.5,s = 50)
    ax0.legend(loc = 'lower right',framealpha = 1)
    ax0.set_xlim(95,125)
    ax0.set_ylim(-20,-5)
    ax0.set_xticks([95,105,115,125])
    ax0.set_xticklabels(['95$^o$E','105$^oE$','115$^oE$','125$^oE$'])
    ax0.set_yticks([-20,-15,-10,-5])
    ax0.set_yticklabels(['20S','15S','10S','5S'])
    ax0.grid(color = 'k',alpha = 0.3)
    ax0.set_title('Location of Milky Sea Sightings Near Java')
    ax0.text(95,-4.4,'A.',fontsize = 13)

    #axis 1 is the boat activity from the WSTMS
    ax1.coastlines(color = 'k',zorder = 5)
    ax1.add_feature(cfeature.LAND,facecolor = '#B2B2B2B2',zorder = 4)
    ax1.set_xlim(95,125)
    ax1.set_ylim(-20,-5)
    ax1.set_xticks([95,105,115,125])
    ax1.set_xticklabels(['95$^o$E','105$^oE$','115$^oE$','125$^oE$'])
    ax1.set_yticks([-20,-15,-10,-5])
    ax1.set_yticklabels(['20S','15S','10S','5S'])
    ax1.grid(color = 'k',alpha = 0.3)
    ax1.set_title('WSTMS Shipping Density 2015-2021')
    ax1.text(95,-4.4,'B.',fontsize = 13)
    cf1 = ax1.contourf(wstms_lons,wstms_lats,wstms_data,levels = np.arange(0,7.25,.25),cmap='gist_rainbow_r',zorder = 1,extend = 'max')

    cax = plt.axes([0.55,0.53,0.35,0.012])
    cb1 = plt.colorbar(cf1,cax = cax,orientation = 'horizontal')
    cb1.set_label('Log-Scaled AIS Observations Per Grid Cell')
    cb1.set_ticks(np.arange(0,7.1,1,dtype = int))
    cb1.set_ticklabels(['10$^0$','10$^1$','10$^2$','10$^3$','10$^4$','10$^5$','10$^6$','10$^7$'])

    #axis 2 is seasonal cycle
    java_sc = []
    for i in range(len(ms_dates)):
        java_sc.append(ms_dates[i].month)
    h2 = ax2.hist(java_sc,bins = np.arange(1,13,1),color = 'k',rwidth = 0.8)
    ax2.set_xticks(np.arange(1.5,13.5,1))
    ax2.set_xticklabels(['JAN','FEB','MAR','APR','MAY','JUN','JUL','AUG','SEP','OCT','NOV','DEC'])
    ax2.set_xlim(1,13.5)
    ax2.set_ylim(0,30)
    ax2.set_yticks(np.arange(0,35,5))
    ax2.grid(color = 'k',alpha = 0.1)
    for i in range(len(h2[0])):
        if h2[0][i] < 10 and h2[0][i] >0:
            ax2.text(np.arange(1.5,13.5,1)[i]-0.1,h2[0][i]+0.4,f'{int(h2[0][i])}')
        elif h2[0][i] >= 10:
            ax2.text(np.arange(1.5,13.5,1)[i]-0.2,h2[0][i]+0.4,f'{int(h2[0][i])}')
    ax2.set_title('Milky Sea Seasonal Cycle Near Java')
    ax2.text(1,31,'C.',fontsize = 13)

    #axis 3 is sightings per decade
    ms_years = [d.year for d in ms_dates]
    h3 = ax3.hist(ms_years,bins = np.arange(1840,2040,10),color = 'k',rwidth=0.8)
    ax3.set_xticks([1845,1865,1885,1905,1925,1945,1965,1985,2005,2025])
    ax3.set_xticklabels(['1840','1860','1880','1900','1920','1940','1960','1980','2000','2020'],rotation = 25)
    ax3.set_title('Milky Sea Sightings Per Decade Near Java')
    ax3.set_ylim(0,17)
    ax3.set_yticks(np.arange(0,18,3))
    ax3.grid(color = 'k',alpha = 0.1)
    ax3.text(1830,17.4,'D.',fontsize = 13)
    for i in range(len(h3[0])):
        if h3[0][i] > 0 and h3[0][i] < 10:
            ax3.text(np.arange(1840,2040,10)[i]+3,h3[0][i]+0.3,f'{int(h3[0][i])}')
        elif h3[0][i] > 10:
            ax3.text(np.arange(1840,2040,10)[i]+1,h3[0][i]+0.3,f'{int(h3[0][i])}')

    plt.subplots_adjust(hspace=0.35)

    plt.savefig('./FIGURES/FIGURE_1.png',bbox_inches = 'tight',dpi = 500)
    plt.savefig('./FIGURES/FIGURE_1.jpg',bbox_inches = 'tight',dpi = 500)

    plt.close()

    return None

if os.path.exists('./FIGURES/FIGURE_1.png') and os.path.exists('./FIGURES/FIGURE_1.jpg'):
    print('FIGURE 1 FOUND! MOVING TO FIGURE 2...')
else:
    data_lats,data_lons,data_dates = load_database_data_for_java(db_file)

    try:
        wstms_lats,wstms_lons,wstms_data = load_processed_wstms_data()
        wstms_data[np.where(np.abs(wstms_data) <= 0)] = np.nan
    except:
        process_wstms_data_for_figure1()
        wstms_lats,wstms_lons,wstms_data = load_processed_wstms_data()
        wstms_data[np.where(np.abs(wstms_data) <= 0)] = np.nan

    make_figure_1(wstms_lats[:-4],wstms_lons,wstms_data[:-4],data_lats,data_lons,data_dates)

###### FIGURE 2 ######

def t_score_lookup(N:int) -> float:
    '''
        Looks up the critical t-value that needs to be exceeded for N-1 degrees
        of freedom assuming a two-tailed t-distribution at a significance level
        of 95%

        Parameters:
            N (int): The number of samples
        
        Returns:
            critical_t (float): The critical t-value to exceed
    '''

    alpha_05 = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,
               6:2.447,7:2.365,8:2.306,9:2.262,10:2.228,
               11:2.201,12:2.179,13:2.160,14:2.145,15:2.131,
               16:2.120,17:2.110,18:2.101,19:2.093,20:2.086,
               21:2.080,22:2.074,23:2.069,24:2.064,25:2.060,
               26:2.056,27:2.052,28:2.048,29:2.045,30:2.042,
               31:2.040,32:2.037,33:2.037,34:2.032,35:2.030,
               36:2.028,37:2.026,38:2.024,39:2.023,40:2.021,
               41:2.020,42:2.018,43:2.017,44:2.015,45:2.014,
               46:2.013,47:2.012,48:2.011,49:2.010,50:2.009,
               51:2.008,52:2.007,53:2.006,54:2.005,55:2.004,
               56:2.003,57:2.002,58:2.002,59:2.001,60:2.000,
               61:2.000,62:1.999,63:1.998,64:1.998,65:1.997,
               66:1.997,67:1.996,68:1.995,69:1.995,70:1.994,
               71:1.994,72:1.993,73:1.993,74:1.993,75:1.992,
               76:1.992,77:1.991,78:1.991,79:1.990,80:1.990,
               81:1.990,82:1.989,83:1.989,84:1.989,85:1.988,
               86:1.988,87:1.988,88:1.987,89:1.987,90:1.987,
               91:1.986,92:1.986,93:1.986,94:1.986,95:1.985,
               96:1.985,97:1.985,98:1.984,99:1.984,100:1.984,
               'inf':1.960}

    if N == 1:
        critical_t = alpha_05[1]
    elif N <= 100:
        critical_t = alpha_05[N-1]
    else:
        critical_t = alpha_05['inf']
    
    return critical_t

def Median_Rank(composite_group:np.ndarray) -> tuple[float]:
    '''
        Calculates the rank of the median of a sorted in ascending order group
        of values from a composite, also returns the value in case that is
        also needed. Based on the Brown and Hall (1999) method to calculate
        composites.

        Parameters:
            composite_group (np.ndarray): The values that go into the composite
        
        Returns:
            M_rank (float): The ordinal rank of the median value
            M_val (float): The median value
    '''

    sorted_group = np.sort(composite_group)

    M_rank = (len(composite_group)+1)/2

    if round(M_rank,1) % 1 == 0:
        M_val = sorted_group[int(M_rank-1)]
    else:
        rank_decimal = M_rank - math.floor(M_rank)
        M_val = sorted_group[math.floor(M_rank)]*(1-rank_decimal) + sorted_group[math.ceil(M_rank)]*(rank_decimal)
    
    return M_rank, M_val

def Lower_Fourths(composite_group:np.ndarray,M_rank:float) -> tuple[float]:
    '''
        Calculates the rank of the lower fourths of a sorted in ascending group
        of values from a composite, also returns the value in case that is
        also needed. Based on the Brown and Hall (1999) method to calculate
        composites.

        Parameters:
            composite group (np.ndarray): The values that go into the composite
            M_rank (float): The ordinal rank of the median value

        Returns:
            LF_rank (float): The ordinal rank of the lower fourths value
            LF_val (float): The value of the lower fourths value
    '''

    sorted_group = np.sort(composite_group)

    LF_rank = (M_rank+1)/2 #calculate the fourth's rank from the Median Rank

    if round(M_rank,1) % 1 == 0:
        LF_val = sorted_group[int(LF_rank-1)]
    else:
        rank_decimal = LF_rank - math.floor(LF_rank)
        LF_val = sorted_group[math.floor(LF_rank)]*(1-rank_decimal) + sorted_group[math.ceil(LF_rank)]*(rank_decimal)

    return LF_rank,LF_val

def Upper_Fourths(composite_group:np.ndarray,M_rank:float) -> tuple[float]:
    '''
        Calculates the rank of the upper fourths of a sorted in ascending
        order group of values from a composite, also returns the value
        in case that is needed. Based on the Brown and Hall (1999) method
        to calculate composites.

        Parameters:
            composite_group (np.ndarray): The values that go itno the composite
            M_rank (float): The ordinal rank of the median

        Returns
    '''

    sorted_group = np.sort(composite_group)

    UF_rank_From_End = (M_rank+1)/2 #calculate the fourth's rank from the Median Rank
    UF_rank = len(sorted_group) - UF_rank_From_End + 1

    if round(UF_rank,1) % 1 == 0:
        UF_val = sorted_group[int(UF_rank-1)]
    else:
        rank_decimal = UF_rank - math.floor(UF_rank)
        UF_val = sorted_group[math.floor(UF_rank)]*(1-rank_decimal) + sorted_group[math.ceil(UF_rank)]*(rank_decimal)

    return UF_rank,UF_val

def Fourths_Distance(composite_group:np.ndarray) -> float:
    '''
        Calculates the distance between the upper and lower fourths as needed
        for the Brown and Hall (1999) method to calculate composites.

        Parameters:
            composite_group (np.ndarray): The value going into the composite
        
        Returns:
            dF (float): The distance between the upper and lower fourths value
    '''
    #calculate the median rank
    M_Rank,M_Value = Median_Rank(composite_group)
    #calculate the lower fourths value and rank
    LF_Rank,LF_Value = Lower_Fourths(composite_group,M_Rank)
    #calculate the upper fourths value and rank
    UF_Rank,UF_Value = Upper_Fourths(composite_group,M_Rank)
    #calculate the fourth's distance/F-spread
    dF = UF_Value - LF_Value

    return dF

def get_composite_t(composite_group:np.ndarray) -> float:
    '''
        Given the values for the composite calculate the t-score for the median
        value to see if this composite is significant when compared against 
        critical t-scores. Based on the Brown and Hall (1999) method for
        calculating composites

        Parameters:
            composite_group (np.ndarray): The values going into the composite
        
        Return:
            t (float): the calculated t-value
    '''

    M = np.median(composite_group)
    dF = Fourths_Distance(composite_group)

    t = (M * 1.075 * np.sqrt(len(composite_group))) / dF

    return t

def t_to_exceed(composite_group:np.ndarray) -> float:
    '''
        Calculates and returns the modified critical t-score value to exceed
        for the composite based on the Brown and Hall (1999) method for
        calculating composites.

        Parameters:
            composite_group (np.ndarray): The values going into the composite

        Return:
            critical_t (float): The calculated critical t-score value to
                exceed for the composite
    '''

    critical_t = t_score_lookup(len(composite_group))/1.075

    return critical_t

def is_group_significant(composite_group:np.ndarray) -> int:
    '''
        Determines if the group of composite values are statistically
        significant according to the methodology of Brown and Hall (1999).

        Parameters:
            composite_group (np.ndarray):

        Return:
            is_sig (bool): whether or not the composite group passes the 
                significance test of Brown and Hall (1999).
    '''

    comp_t = get_composite_t(composite_group)

    crit_t = t_to_exceed(composite_group)

    if comp_t > 0 and comp_t >= crit_t:
        return 1
    elif comp_t < 0 and comp_t <= -1*crit_t:
        return 1
    else:
        return 0

def make_significance_mask(composite_array:np.ndarray) -> np.ndarray:
    '''
        Given a 3-D array of values loop over the array determining whether
        or not the composite is significant using the modified t-value method 
        of Brown and Hall (1999).

        Parameters:
            composite_array (np.ndarray): A (time,lat,lon) array of values to
                composite
        
        Returns:
            sig_mask (np.ndarray): A (lat,lon) array of boolean values marking
                where the composite passes the significance test
    '''

    sig_mask = np.zeros((composite_array.shape[1],composite_array.shape[2]))

    for i in range(composite_array.shape[1]):
        for j in range(composite_array.shape[2]):
            if np.sum(np.isnan(composite_array[:,i,j])) == 0:
                sig_mask[i,j] = is_group_significant(composite_array[:,i,j])
    
    return sig_mask

def apply_significance_mask(composite_array:np.ndarray,mask_array:np.ndarray) -> np.ndarray:
    '''
        Apply a created significance mask to a composite array.

        Parameters:
            composite_array (np.ndarray): The array of composite values to mask
            mask_array (np.ndarray): The boolean mask to apply

        Returns:
            maksed_composite_array (np.ndarray): The masked array of composites
    '''

    masked_composite_array = np.copy(composite_array)

    for i in range(mask_array.shape[0]):
        for j in range(mask_array.shape[1]):
            if mask_array[i,j] == 0:
                masked_composite_array[:,i,j] = np.nan
    
    return masked_composite_array

def get_significant_composite(array_to_composite:np.ndarray) -> np.ndarray:
    '''
        Given the data to composite calculate and return the masked composite
        using the methodology outlined in Brown and Hall (1999).

        Parameters:
            array_to_composites (np.ndarray): The data to composite in the form
            of (time, lat, lon)

        Returns:
            masked_composite (np.ndarray): The generated composite, masked to
                only have the values deemed significant according to the
                methodology of Brown and Hall (1999).
    '''
    #make the significance mask
    sig_mask = make_significance_mask(array_to_composite)
    #apply the significance mask
    masked_composite_array = apply_significance_mask(array_to_composite,sig_mask)
    #take the mean down the time axis
    masked_composite = np.nanmedian(masked_composite_array,axis = 0)
    #return the masked_composite

    return masked_composite

def load_ausmi_data(ausmi_file:str) -> tuple[np.ndarray]:
    '''
        Loads the data to calculate the AUSMI index from the provided script
        named Download_ERA5_Data.py. Returns the calculated AUSMI index as well
        as the time information for the data.

        Parameters:
            ausmi_file (str): The filepath to the downloaded ERA5 data

        Returns:
            au_dates (np.ndarray): The dates that go with the AUSMI data
            au_index (np.ndarray): The AUSMI index itself
    '''

    au_time = ma.getdata(Dataset(ausmi_file).variables['valid_time'][:])
    au_dates = np.array([dt.datetime.fromtimestamp(time) + dt.timedelta(hours=13) for time in au_time])
    au_dates = np.array([dt.datetime(aud.year,aud.month,1) for aud in au_dates])
    au_u850 = ma.getdata(Dataset(ausmi_file).variables['u'][:,0,:,:])
    au_index = np.nanmean(au_u850[:],axis = (1,2))

    return au_dates,au_index

def convert_separate_monthly_data(years:np.ndarray,jan:np.ndarray,feb:np.ndarray,
                                  mar:np.ndarray,apr:np.ndarray,may:np.ndarray,
                                  jun:np.ndarray,jul:np.ndarray,aug:np.ndarray,
                                  sep:np.ndarray,oct:np.ndarray, nov:np.ndarray,
                                  dec:np.ndarray) -> tuple[np.ndarray]:
    '''
        Takes the Niño 3.4 data which is stored in separate monthly arrays by
        year and converts it into a single time series array

        Parameters:
            years (np.array): NumPy array containing the years for the data
            jan (np.array): Numpy array containing the data for January
            feb (np.array): Numpy array containing the data for February
            mar (np.array): Numpy array containing the data for March
            apr (np.array): Numpy array containing the data for April
            may (np.array): Numpy array containing the data for May
            jun (np.array): Numpy array containing the data for June
            jul (np.array): Numpy array containing the data for July
            aug (np.array): Numpy array containing the data for August
            sep (np.array): Numpy array containing the data for September
            oct (np.array): Numpy array containing the data for October
            nov (np.array): Numpy array containing the data for November
            dec (np.array): Numpy array containing the data for December
        
        Returns:
            date_array (np.array): Numpy array containing the dates
            all_data_array (np.array): Numpy array containing the data

    '''
    #grab the years for the data
    start_year = int(years[0])
    end_year = int(years[-1]+1)
    #make an array for the combined dates
    date_array = []
    for i in range(end_year-start_year):
        for j in range(12):
            date_array.append(dt.datetime(start_year+i,j+1,1))

    date_array = np.array(date_array)

    #convert the monthly data arrays into a combined array
    all_data_array = []
    for i in range(len(jan)):
        all_data_array.append(jan[i])
        all_data_array.append(feb[i])
        all_data_array.append(mar[i])
        all_data_array.append(apr[i])
        all_data_array.append(may[i])
        all_data_array.append(jun[i])
        all_data_array.append(jul[i])
        all_data_array.append(aug[i])
        all_data_array.append(sep[i])
        all_data_array.append(oct[i])
        all_data_array.append(nov[i])
        all_data_array.append(dec[i])
    
    all_data_array = np.array(all_data_array)

    return date_array,all_data_array

def load_n34_data(n34_file:str) -> tuple[np.ndarray]:
    '''
        Loads the data for the Niño 3.4 index and returns the index as a time
        series and the corresponding monthly dates for the time series.

        Parameters:
            n34_file (str): The filepath to the Niño 3.4 index data
        
        Returns:
            n34_dates (np.ndarray): The dates that go with the Niño 3.4 index 
            n34_data (np.ndarray): The Niño 3.4 index data
    '''

    n34_year,n34_jan,n34_feb,n34_mar,n34_apr,n34_may,n34_jun,n34_jul,n34_aug,n34_sep,n34_oct,n34_nov,n34_dec = np.loadtxt(n34_file,unpack=True)

    n34_dates,n34_data = convert_separate_monthly_data(n34_year,n34_jan,n34_feb,n34_mar,n34_apr,n34_may,n34_jun,n34_jul,n34_aug,n34_sep,n34_oct,n34_nov,n34_dec)

    #take off the missing values at the ends
    n34_dates = n34_dates[:-8]
    n34_data = n34_data[:-8]

    return n34_dates, n34_data

def load_dmi_data(dmi_file:str) -> tuple[np.ndarray]:
    '''
        Loads the climate-change corrected DMI data from the provided file

        Parameters:
            dmi_file (str): The file containing the climate change corrected DMI data

        Returns:
            dmi_dates (np.ndarray): The time-information for the DMI
            dmi_data (np.ndarray): The data for the DMI
    '''

    dmi_days,dmi_values = np.loadtxt(dmi_file,unpack = True,dtype = str, delimiter=',')
    dmi_dates = np.array([dt.datetime(1870,1,1) + dt.timedelta(days = int(d)) for d in dmi_days])
    dmi_dates = np.array([dt.datetime(d.year,d.month,1) for d in dmi_dates])
    dmi_data = np.array([float(val) for val in dmi_values])

    return dmi_dates,dmi_data

def load_OISSTv2_data(oisst_file:str) -> tuple[np.ndarray]:
    '''
        Loads the data from the OISSTv2.1 file provided so that it can be 
        composited.

        Parameters:
            oisst_file (str): The filepath to the OISSTv2.1 data

        Returns:
            oisst_lats (np.ndarray): Latitude information for the OISSTv2.1 data
            oisst_lons (np.ndarray): Longitude information for the OISSTv2.1 data
            oisst_dates (np.ndarray): Temporal information for the OISSTv2.1 data
            oisst_data (np.ndarray): The OISSTv2.1 data
    '''

    oisst_dataset = Dataset(oisst_file)

    oisst_lats = oisst_dataset.variables['lat'][280:340]
    oisst_lons = oisst_dataset.variables['lon'][400:480]
    oisst_time = ma.getdata(oisst_dataset.variables['time'][:])
    oisst_dates = np.array([dt.datetime(1800,1,1) + dt.timedelta(days = t) for t in oisst_time])
    oisst_data = oisst_dataset.variables['sst'][:,280:340,400:480]

    return oisst_lats, oisst_lons, oisst_dates, oisst_data

def load_OISSTv2_climatology(oisst_clim_file:str) -> tuple[np.ndarray]:
    '''
        Loads the data from the OISSTv2.1 climatology file provided so that it
        can be used to generate anomalies for the composite.

        Parameters:
            oisst_clim_file (str): The filepath to the OISSTv2.1 data

        Returns:
            oisst_clim_lats (np.ndarray): Latitude information for the OISSTv2.1 data
            oisst_clim_lons (np.ndarray): Longitude information for the OISSTv2.1 data
            oisst_clim_data (np.ndarray): The OISSTv2.1 data
    '''

    oisst_clim_dataset = Dataset(oisst_clim_file)

    oisst_clim_lats = oisst_clim_dataset.variables['lat'][280:340]
    oisst_clim_lons = oisst_clim_dataset.variables['lon'][400:480]
    oisst_clim_data = oisst_clim_dataset.variables['sst'][:,280:340,400:480]

    oisst_clim_data[np.where(oisst_clim_data <= -9999)] = np.nan
    
    return oisst_clim_lats, oisst_clim_lons, oisst_clim_data

def calculate_OISSTv2_anoms(oisst_dates:np.ndarray,oisst_data:np.ndarray,
                            oisst_clim:np.ndarray) -> np.ndarray:
    '''
        Calculates the monthly anomalies for the OISSTv2.1 data using the
        climatology provided alongside it.

        Parameters:
            oisst_dates (np.ndarray): The time information for OISSTv2.1
            oisst_data (np.ndarray): The OISSTv2.1 data
            oisst_clim (np.ndarray): The climatology data for OISSTv2.1

        Returns:
            oisst_anom (np.ndarray): The calculated monthly anomalies
    '''
    
    oisst_anom = np.empty(oisst_data.shape)

    for i in range(len(oisst_dates)):
        oisst_anom[i] = oisst_data[i] - oisst_clim[oisst_dates[i].month-1]

    oisst_anom[np.where(oisst_anom <= -9999)] = np.nan

    return oisst_anom

def classify_months_n34(n34_data:np.ndarray) -> np.ndarray:
    '''
        Classifies time-periods/months as being positive ENSO (1), negative
        ENSO (-1), or neutral ENSO (0) months using the provided Niño 3.4 
        index data.

        Parameters:
            n34_data (np.ndarray): The data for the Niño 3.4 index

        Returns:
            n34_month_classes (np.ndarray): The classification for each month
    '''

    n34_month_classes = np.zeros(len(n34_data))

    streak_counter = 0
    i_counter = 0
    while i_counter < len(n34_data):
        if np.abs(n34_data[i_counter]) >= 0.5:
            streak_counter = 1
            i_sign = np.sign(n34_data[i_counter])
            for j in range(i_counter+1,len(n34_data)):
                if np.sign(n34_data[j]) == i_sign and np.abs(n34_data[j]) >= 0.5:
                    streak_counter += 1
                elif streak_counter >= 4:
                    n34_month_classes[i_counter:i_counter+streak_counter] = i_sign
                    i_counter = j-1
                    streak_counter = 0
                    break
                else:
                    streak_counter = 0
                    i_counter = j-1
                    break
        i_counter+=1
    
    return n34_month_classes

def classify_months_dmi(dmi_data:np.ndarray) -> np.ndarray:
    '''
        Classifies time-periods/months as being positive IOD (1), negative
        IOD (-1), and neutral IOD (0) using the provided Dipole Mode Index data

        Parameters:
            dmi_data (np.ndarray): The data for the DMI

        Returns:
            dmi_month_classes (np.ndarray): The classification for each month
    '''

    dmi_month_classes = np.zeros(len(dmi_data))
    for i in range(len(dmi_data)):
        if dmi_data[i] >= 0.25:
            dmi_month_classes[i] = 1
        elif dmi_data[i] <= -0.25:
            dmi_month_classes[i] = -1

    return dmi_month_classes

def classify_years_ausmi(au_dates:np.ndarray,au_data:np.ndarray) -> np.ndarray:
    '''
        Assigns each year a value based on the strength of that years
        Indo-Australian monsoon as measured using AUSMI.

        Parameters:
            au_dates (np.ndarray): The date information for the AUSMI
            au_data (np.ndarray): The AUSMI data

        Returns:
            au_yearly_classes (np.ndarray): The classification for each year
    '''

    au_years = np.array(sorted(list(set([aud.year for aud in au_dates]))))
    au_yearly_classes = np.empty(len(au_years))
    for i in range(len(au_years)):
        year_ray = []
        for k in range(len(au_data)):
            if au_dates[k].year == au_years[i] and au_dates[k].month >= 6 and au_dates[k].month <= 9:
                year_ray.append(au_data[k])
        au_yearly_classes[i] = np.mean(year_ray)

    return au_yearly_classes

def produce_masks_for_figure_2(dmi_dates:np.ndarray,dmi_data:np.ndarray,
                               n34_dates:np.ndarray,n34_data:np.ndarray,
                               au_dates:np.ndarray,au_data:np.ndarray,
                               oisst_dates:np.ndarray,oisst_anoms:np.ndarray) -> tuple[np.ndarray]:
    '''
        Produced the masked composites plotted in Figure 2 using the
        methodology of Brown and Hall (1999).

        Parameters:
            dmi_dates (np.ndarray): The dates corresponding to dmi_data
            dmi_data (np.ndarray): the constructed DMI data
            n34_dates (np.ndarray): The dates corresponding to n34_data
            n34_data (np.ndarray): The constructed Niño 3.4 index data
            au_dates (np.ndarray): The dates corresponding to au_data
            au_data (np.ndarray): The constructed AUSMI data
            oisst_dates (np.ndarray): The dates corresponding to oisst_anoms
            oisst_anoms (np.ndarray): The SST Anomalies to composite

        Returns:
            MASKED_SST_COMP_ARRAY (np.ndarray): An array contianing the masked
                SST composites based on the methdology of Brown and Hall (1999)
    '''

    #get the classifications for the months/years
    dmi_month_classes = classify_months_dmi(dmi_data)
    n34_month_classes = classify_months_n34(n34_data)
    au_yearly_classes = classify_years_ausmi(au_dates,au_data)

    #make the dates line up
    SST_MATCHED_IOD_DATES = dmi_dates[1340:-8]
    SST_MATCHED_IOD_CLASS = dmi_month_classes[1340:-8]
    SST_MATCHED_N34_DATES = n34_dates[1340:-8]
    SST_MATCHED_N34_CLASS = n34_month_classes[1340:-8]
    SST_MATCHED_IAM_DATES = np.array(sorted(list(set([aud.year for aud in au_dates]))))[30:]
    SST_MATCHED_IAM_CLASS = au_yearly_classes[30:]

    #now do the DMI classification and masking
    POS_IOD_Summer_Inds = []
    NEU_IOD_Summer_Inds = []
    NEG_IOD_Summer_Inds = []
    for i in range(len(SST_MATCHED_IOD_CLASS)):
        if SST_MATCHED_IOD_DATES[i].month >= 6 and SST_MATCHED_IOD_DATES[i].month <= 9:
            if SST_MATCHED_IOD_CLASS[i] == 1:
                POS_IOD_Summer_Inds.append(i)
            elif SST_MATCHED_IOD_CLASS[i] == 0:
                NEU_IOD_Summer_Inds.append(i)
            elif SST_MATCHED_IOD_CLASS[i] == -1:
                NEG_IOD_Summer_Inds.append(i)
    
    POS_IOD_ANOM_SST = oisst_anoms[POS_IOD_Summer_Inds]
    NEU_IOD_ANOM_SST = oisst_anoms[NEU_IOD_Summer_Inds]
    NEG_IOD_ANOM_SST = oisst_anoms[NEG_IOD_Summer_Inds]

    POS_IOD_ANOM_SIG_MASK = make_significance_mask(POS_IOD_ANOM_SST)
    NEU_IOD_ANOM_SIG_MASK = make_significance_mask(NEU_IOD_ANOM_SST)
    NEG_IOD_ANOM_SIG_MASK = make_significance_mask(NEG_IOD_ANOM_SST)

    MASKED_POS_IOD_ANOM_SST = apply_significance_mask(POS_IOD_ANOM_SST,POS_IOD_ANOM_SIG_MASK)
    MASKED_NEU_IOD_ANOM_SST = apply_significance_mask(NEU_IOD_ANOM_SST,NEU_IOD_ANOM_SIG_MASK)
    MASKED_NEG_IOD_ANOM_SST = apply_significance_mask(NEG_IOD_ANOM_SST,NEG_IOD_ANOM_SIG_MASK)

    #now do the Niño 3.4 classification and masking
    POS_ENSO_Summer_Inds = []
    NEU_ENSO_Summer_Inds = []
    NEG_ENSO_Summer_Inds = []
    for i in range(len(SST_MATCHED_N34_CLASS)):
        if SST_MATCHED_N34_DATES[i].month >= 6 and SST_MATCHED_N34_DATES[i].month <= 9:
            if SST_MATCHED_N34_CLASS[i] == 1:
                POS_ENSO_Summer_Inds.append(i)
            elif SST_MATCHED_N34_CLASS[i] == 0:
                NEU_ENSO_Summer_Inds.append(i)
            elif SST_MATCHED_N34_CLASS[i] == -1:
                NEG_ENSO_Summer_Inds.append(i)

    POS_ENSO_ANOM_SST = oisst_anoms[POS_ENSO_Summer_Inds]
    NEU_ENSO_ANOM_SST = oisst_anoms[NEU_ENSO_Summer_Inds]
    NEG_ENSO_ANOM_SST = oisst_anoms[NEG_ENSO_Summer_Inds]

    #make the significance masks for the anomalies
    POS_ENSO_ANOM_SIG_MASK = make_significance_mask(POS_ENSO_ANOM_SST)
    NEU_ENSO_ANOM_SIG_MASK = make_significance_mask(NEU_ENSO_ANOM_SST)
    NEG_ENSO_ANOM_SIG_MASK = make_significance_mask(NEG_ENSO_ANOM_SST)

    MASKED_POS_ENSO_ANOM_SST = apply_significance_mask(POS_ENSO_ANOM_SST,POS_ENSO_ANOM_SIG_MASK)
    MASKED_NEU_ENSO_ANOM_SST = apply_significance_mask(NEU_ENSO_ANOM_SST,NEU_ENSO_ANOM_SIG_MASK)
    MASKED_NEG_ENSO_ANOM_SST = apply_significance_mask(NEG_ENSO_ANOM_SST,NEG_ENSO_ANOM_SIG_MASK)

    #now to get the AUSMI masks
    STR_MON_Summer_Inds = []
    AVE_MON_Summer_Inds = []
    WEAK_MON_Summer_Inds = []
    for i in range(len(SST_MATCHED_IAM_CLASS)):
        for k in range(len(oisst_dates)):
            if oisst_dates[k].year == SST_MATCHED_IAM_DATES[i] and oisst_dates[k].month >= 6 and oisst_dates[k].month <= 9:
                if SST_MATCHED_IAM_CLASS[i] <= np.quantile(au_yearly_classes,0.2):
                    STR_MON_Summer_Inds.append(k)
                elif SST_MATCHED_IAM_CLASS[i] >= np.quantile(au_yearly_classes,0.8):
                    WEAK_MON_Summer_Inds.append(k)
                else:
                    AVE_MON_Summer_Inds.append(k)

    STR_MON_ANOM_SST = oisst_anoms[STR_MON_Summer_Inds]
    AVE_MON_ANOM_SST = oisst_anoms[AVE_MON_Summer_Inds]
    WEAK_MON_ANOM_SST = oisst_anoms[WEAK_MON_Summer_Inds]

    #make the significance masks for the anomalies
    STR_MON_ANOM_SIG_MASK = make_significance_mask(STR_MON_ANOM_SST)
    AVE_MON_ANOM_SIG_MASK = make_significance_mask(AVE_MON_ANOM_SST)
    WEAK_MON_ANOM_SIG_MASK = make_significance_mask(WEAK_MON_ANOM_SST)

    MASKED_STR_MON_ANOM_SST = apply_significance_mask(STR_MON_ANOM_SST,STR_MON_ANOM_SIG_MASK)
    MASKED_AVE_MON_ANOM_SST = apply_significance_mask(AVE_MON_ANOM_SST,AVE_MON_ANOM_SIG_MASK)
    MASKED_WEAK_MON_ANOM_SST = apply_significance_mask(WEAK_MON_ANOM_SST,WEAK_MON_ANOM_SIG_MASK)

    MASKED_SST_COMP_ARRAY = np.array([np.array([MASKED_POS_IOD_ANOM_SST,MASKED_NEU_IOD_ANOM_SST,MASKED_NEG_IOD_ANOM_SST],dtype = object),
                                      np.array([MASKED_POS_ENSO_ANOM_SST,MASKED_NEU_ENSO_ANOM_SST,MASKED_NEG_ENSO_ANOM_SST],dtype = object),
                                      np.array([MASKED_STR_MON_ANOM_SST,MASKED_AVE_MON_ANOM_SST,MASKED_WEAK_MON_ANOM_SST],dtype = object)],dtype = object)

    return MASKED_SST_COMP_ARRAY

def make_figure_2(oisst_lats:np.ndarray,oisst_lons:np.ndarray,
                  comp_array:np.ndarray) -> None:
    '''
        Generates and saves Figure 2

        Parameters:
            oisst_lats (np.ndarray): The latitude info for the OISSTv2 data
            oisst_lons (np.ndarray): The longitude info for the OISSTv2 data
            comp_array (np.ndarray): An array containing the pre-calculated 
                composites using the methodology of Brown and Hall (1999)
        
        Returns:
            None
    '''

    #set up the figure and the axes
    fig,ax = plt.subplots(3,3,figsize = (16,13),subplot_kw={'projection':ccrs.PlateCarree()})

    #set up the settings for all of the figures
    con_levs = np.arange(-1,1.25,0.25)
    custom_cm_list = ["#007FB6","#FFFFFF","#AE0123"]
    custom_cm = LinearSegmentedColormap.from_list('custom_cmap',custom_cm_list,N = len(con_levs))
    con_linestyles = ['-']

    for row in ax:
        for item in row:
            item.set_facecolor("#DADADA")
            item.set_xticks([100,105,110,115,120])
            item.set_xticklabels(['100$^o$E','105$^o$E','110$^o$E','115$^o$E','120$^o$E'])
            item.set_yticks([-20,-15,-10,-5])
            item.set_yticklabels(['20$^o$S','15$^o$S','10$^o$S','5$^o$S'])
            item.set_xlim(100,120)
            item.set_ylim(-20,-5)
            item.add_feature(cfeature.LAND,color = "#B2B2B2")
    
    #axis 0,0 is Positive IOD SST Composite
    cf00 = ax[0,0].contourf(oisst_lons,oisst_lats,np.median(comp_array[0,0],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c00 = ax[0,0].contour(oisst_lons,oisst_lats,np.median(comp_array[0,0],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[0,0].clabel(c00,inline = True, fontsize = 10, colors = 'k')
    ax[0,0].coastlines(color = 'k')

    #axis 0,1 is Neutral IOD SST Composite
    cf01 = ax[0,1].contourf(oisst_lons,oisst_lats,np.median(comp_array[0,1],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c01 = ax[0,1].contour(oisst_lons,oisst_lats,np.median(comp_array[0,1],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[0,1].clabel(c01,inline = True, fontsize = 10, colors = 'k')
    ax[0,1].coastlines(color = 'k')

    #axis 0,2 is Negative IOD SST Composite
    cf02 = ax[0,2].contourf(oisst_lons,oisst_lats,np.median(comp_array[0,2],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c02 = ax[0,2].contour(oisst_lons,oisst_lats,np.median(comp_array[0,2],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[0,2].clabel(c02,inline = True, fontsize = 10, colors = 'k')
    ax[0,2].coastlines(color = 'k')

    #axis 1,0 is Positive ENSO SST Composite
    cf10 = ax[1,0].contourf(oisst_lons,oisst_lats,np.median(comp_array[1,0],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c10 = ax[1,0].contour(oisst_lons,oisst_lats,np.median(comp_array[1,0],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[1,0].clabel(c10,inline = True, fontsize = 10, colors = 'k')
    ax[1,0].coastlines(color = 'k')

    #axis 1,1 is Neutral ENSO SST Composite
    cf11 = ax[1,1].contourf(oisst_lons,oisst_lats,np.median(comp_array[1,1],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c11 = ax[1,1].contour(oisst_lons,oisst_lats,np.median(comp_array[1,1],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[1,1].clabel(c11,inline = True, fontsize = 10, colors = 'k')
    ax[1,1].coastlines(color = 'k')

    #axis 1,2 is Negative ENSO SST Composite
    cf12 = ax[1,2].contourf(oisst_lons,oisst_lats,np.median(comp_array[1,2],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c12 = ax[1,2].contour(oisst_lons,oisst_lats,np.median(comp_array[1,2],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[1,2].clabel(c12,inline = True, fontsize = 10, colors = 'k')
    ax[1,2].coastlines(color = 'k')

    #axis 2,0 is Strong IAM SST Composite
    cf20 = ax[2,0].contourf(oisst_lons,oisst_lats,np.median(comp_array[2,0],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c20 = ax[2,0].contour(oisst_lons,oisst_lats,np.median(comp_array[2,0],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[2,0].clabel(c20,inline = True, fontsize = 10, colors = 'k')
    ax[2,0].coastlines(color = 'k')

    #axis 2,1 is Typical/Average IAM SST Composite
    cf21 = ax[2,1].contourf(oisst_lons,oisst_lats,np.median(comp_array[2,1],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c21 = ax[2,1].contour(oisst_lons,oisst_lats,np.median(comp_array[2,1],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[2,1].clabel(c21,inline = True, fontsize = 10, colors = 'k')
    ax[2,1].coastlines(color = 'k')

    #axis 2,2 is Weak IAM SST Composite
    cf22 = ax[2,2].contourf(oisst_lons,oisst_lats,np.median(comp_array[2,2],axis = 0),levels = con_levs,cmap = custom_cm,extend = 'both')
    c22 = ax[2,2].contour(oisst_lons,oisst_lats,np.median(comp_array[2,2],axis = 0),levels = con_levs,linestyles = con_linestyles, colors = 'k')
    ax[2,2].clabel(c22,inline = True, fontsize = 10, colors = 'k')
    ax[2,2].coastlines(color = 'k')
    
    #add text labels to the plots
    ax[0,0].text(98.3,-4.2,'A.',color = 'k',fontsize = 14)
    ax[0,1].text(98.3,-4.2,'B.',color = 'k',fontsize = 14)
    ax[0,2].text(98.3,-4.2,'C.',color = 'k',fontsize = 14)
    ax[1,0].text(98.3,-4.2,'D.',color = 'k',fontsize = 14)
    ax[1,1].text(98.3,-4.2,'E.',color = 'k',fontsize = 14)
    ax[1,2].text(98.3,-4.2,'F.',color = 'k',fontsize = 14)
    ax[2,0].text(98.3,-4.2,'G.',color = 'k',fontsize = 14)
    ax[2,1].text(98.3,-4.2,'H.',color = 'k',fontsize = 14)
    ax[2,2].text(98.3,-4.2,'I.',color = 'k',fontsize = 14)

    #add titles to the plots
    ax[0,0].set_title(f'Positive IOD Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[0,1].set_title(f'Neutral IOD Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[0,2].set_title(f'Negative IOD Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[1,0].set_title(f'Positive ENSO Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[1,1].set_title(f'Neutral ENSO Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[1,2].set_title(f'Negative ENSO Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[2,0].set_title(f'Strong Austral Winter IAM Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[2,1].set_title(f'Average Austral Winter IAM Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    ax[2,2].set_title(f'Weak Austral Winter IAM Anomalous SST\nComposite (N = {int(comp_array[0,0].shape[0])})')
    
    #add a colorbar
    cax = fig.add_axes([0.2,0.05,0.6,0.02])
    cb = fig.colorbar(cf00,cax=cax,orientation = 'horizontal')
    cb.set_label(label = 'SST Anomaly [$^o$C]',fontsize = 14)

    #add an overall title
    plt.suptitle('Austral Winter Anomalous SST Composites',fontsize = 16)

    #adjust subplots
    plt.subplots_adjust(top = 0.94)

    plt.savefig('./FIGURES/FIGURE_2.png',dpi = 500,bbox_inches = 'tight')
    plt.savefig('./FIGURES/FIGURE_2.jpg',dpi = 500,bbox_inches = 'tight')

    plt.close()

    return None

if os.path.exists('./FIGURES/FIGURE_2.png') and os.path.exists('./FIGURES/FIGURE_2.jpg'):
    print('FIGURE 2 FOUND! MOVING TO FIGURE 3...')
else:
    #load in the needed data
    au_dates,au_data = load_ausmi_data(ausmi_file)
    dmi_dates,dmi_data = load_dmi_data(dmi_file)
    n34_dates,n34_data = load_n34_data(n34_file)
    oisst_lats,oisst_lons,oisst_dates,oisst_data = load_OISSTv2_data(oisstv2_file)
    _,_,oisst_clim_data = load_OISSTv2_climatology(oisstv2_clim_file)

    #process the data as needed
    oisst_anoms = calculate_OISSTv2_anoms(oisst_dates,oisst_data,oisst_clim_data)

    #get the needed composite masks
    comp_array = produce_masks_for_figure_2(dmi_dates,dmi_data,n34_dates,n34_data,
                                            au_dates,au_data,oisst_dates,oisst_anoms)
    
    make_figure_2(oisst_lats,oisst_lons,comp_array)


###### FIGURE 3 ######
def load_tsm_file(filename:str = './DATA/TIMESERIES/020.txt') -> tuple[np.ndarray]:
    '''
        Loads in a Time Series file made by TimeSeriesMaker.py to get the
        weights needed to generate the SWIMS time series. This only returns the 
        weights with the highest number of verifications.

        Parameters:
            filename (str): The timeseries file to load, default is set to the
                best performing file which is used in the publication

        Returns:
            dmi (np.ndarray): The weights for the DMI time series
            sc (np.ndarray): The weights for the seasonal cycle near of Milky
                Sea observations near Java
            au (np.ndarray): The weights for the AUSMI time series
            n34 (np.ndarray): The weights for the Niño 3.4 index time series
            num_ver (np.ndarray): Number of verified time periods in the top 10
                time periods identified by this set of weights for the SWIMS
    '''

    dmi,sc,au,n34,verified = np.loadtxt(filename,delimiter=',',unpack = True, skiprows = 1)
    max_ver = np.nanmax(verified)
    dmi = dmi[np.where(verified >= max_ver)]
    sc = sc[np.where(verified >= max_ver)]
    au = au[np.where(verified >= max_ver)]
    n34 = n34[np.where(verified >= max_ver)]
    num_ver = verified[np.where(verified >= max_ver)]

    return dmi,sc,au,n34,num_ver

def load_database_data(db_file:str) -> tuple[np.ndarray]:
    '''
        Loads in the data from the milky sea database of Hudson & Miller 2025,
        filters it to just the area of interest near Java and returns it as a
        set of numpy arrays.

        Parameters:
            db_file (str): The file containing the database

        Returns:
            ob_lats (np.ndarray): The latitude information for the milky sea
                observations
            ob_lons (np.ndarray): The longitude information for the milky sea
                observations
            ob_dates (np.ndarray): The dates of the milky sea observations
    '''

    #load in the data
    db_df = pd.read_csv(db_file, sep = '\t')
    ob_start_dates = db_df['Observation Start Date'].values
    ob_end_dates = db_df['Observation End Date'].values
    ob_lon_strs = db_df['Approximate Lon'].values
    ob_lat_strs = db_df['Approximate Lat'].values

    # put into a usable form
    ob_dates,_ = tsm.convert_dates(ob_start_dates,ob_end_dates)
    ob_lats = np.array([tsm.get_loc_in_degrees(obl) for obl in ob_lat_strs])
    ob_lons = np.array([tsm.get_loc_in_degrees(obl) for obl in ob_lon_strs])

    #limit to the area near Java
    JAVA_BOX = [90,-20,120,-5]
    ob_lats,ob_lons,ob_dates = box_classify(JAVA_BOX,ob_lats,ob_lons,ob_dates)

    return ob_lats,ob_lons,ob_dates

def get_SWIMS_plot_data(au_file:str,dmi_file:str,n34_file:str,db_file:str) -> np.ndarray:
    '''
        Loads in the data needed for the SWIMS time series plot (Figure 3),
        data is loaded and processed based on the TimeSeriesMaker file
        being used.
    '''

    #load in the various data files
    au_dates,au_data = load_ausmi_data(au_file)
    dmi_dates,dmi_data = load_dmi_data(dmi_file)
    n34_dates,n34_data = load_n34_data(n34_file)
    ob_lats,ob_lons,ob_dates = load_database_data(db_file)
    
    #create the seasonal cycle data for Java
    java_sc = np.zeros(12)
    for i in range(len(ob_dates)):
        java_sc[ob_dates[i].month-1] += 1
    java_sc /= len(ob_dates)
    java_sc /= np.max(java_sc)

    #convert the seasonal cycle to a yearly timeseries
    java_sc_dates = n34_dates.copy()
    java_sc_data = np.empty(len(java_sc_dates))
    for i in range(len(java_sc_dates)):
        java_sc_data[i] = java_sc[java_sc_dates[i].month-1]

    #convert the timeseries to units of standard deviations
    au_std_data = tsm.standardize_1d(au_data)
    dmi_std_data = tsm.standardize_1d(dmi_data)
    n34_std_data = tsm.standardize_1d(n34_data)

    #time limit everything to the timeperiod of 1960 Onwards
    ob_dates_1960s_Present,_ = tsm.grab_data_past_date(ob_dates,ob_dates,dt.datetime(1960,1,1))
    au_SWIMS_dates,au_SWIMS_data = tsm.grab_data_past_date(au_dates,au_std_data,dt.datetime(1960,1,1),lags = 2)
    dmi_SWIMS_dates,dmi_SWIMS_data = tsm.grab_data_past_date(dmi_dates,dmi_std_data,dt.datetime(1960,1,1))
    java_sc_SWIMS_dates,java_sc_SWIMS_data = tsm.grab_data_past_date(java_sc_dates,java_sc_data,dt.datetime(1960,1,1))
    n34_SWIMS_dates,n34_SWIMS_data = tsm.grab_data_past_date(n34_dates,n34_std_data,dt.datetime(1960,1,1))

    #time limit things to be before 2024
    ob_dates_1960s_2024,_ = tsm.grab_data_before_date(ob_dates_1960s_Present,ob_dates_1960s_Present,dt.datetime(2024,1,1))
    au_SWIMS_dates,au_SWIMS_data = tsm.grab_data_before_date(au_SWIMS_dates,au_SWIMS_data,dt.datetime(2024,1,1))
    dmi_SWIMS_dates,dmi_SWIMS_data = tsm.grab_data_before_date(dmi_SWIMS_dates,dmi_SWIMS_data,dt.datetime(2024,1,1))
    java_sc_SWIMS_dates,java_sc_SWIMS_data = tsm.grab_data_before_date(java_sc_SWIMS_dates,java_sc_SWIMS_data,dt.datetime(2024,1,1))
    n34_SWIMS_dates,n34_SWIMS_data = tsm.grab_data_before_date(n34_SWIMS_dates,n34_SWIMS_data,dt.datetime(2024,1,1))
    
    return np.array([ob_dates_1960s_2024,au_SWIMS_dates,au_SWIMS_data,dmi_SWIMS_dates,dmi_SWIMS_data,java_sc_SWIMS_dates,java_sc_SWIMS_data,n34_SWIMS_dates,n34_SWIMS_data],dtype = object)

def make_figure_3(tsm_file:str,data_vector:np.ndarray) -> None:
    '''
        Given the necessary data makes figure 3 and saves it as both a jpg and png

        Parameters:
            tsm_file (str): The file containing the time series weights
            data_vector (np.ndarray): The output of get_SWIMS_plot_data()

        Returns:
            None
    '''

    #make the figure and the axes
    fig = plt.figure(figsize = (14,12))
    ax0 = plt.subplot(3,1,1)
    ax1 = plt.subplot(3,1,2)
    ax2 = plt.subplot(3,2,5)
    ax3 = plt.subplot(3,2,6)

    '''
    0: ob_dates_1960s_2024
    1: au_SWIMS_dates
    2: au_SWIMS_data
    3: dmi_SWIMS_dates
    4: dmi_sjma_data
    5: java_sc_SWIMS_dates
    6: java_sc_SWIMS_data
    7: n34_SWIMS_dates
    8: n34_SWIMS_data
    '''

    #make the time series from the weights
    dmi_weights,sc_weights,au_weights,n34_weights,_ = load_tsm_file(tsm_file)
    au_ts = np.mean(au_weights) * data_vector[2]
    dmi_ts = np.mean(dmi_weights) * data_vector[4]
    sc_ts = np.mean(sc_weights) * data_vector[6]
    n34_ts = np.mean(n34_weights) * data_vector[8]
    SWIMS_ts = au_ts + dmi_ts + sc_ts + n34_ts

    #convert the ts to standard deviations
    au_ts_std = (au_ts - np.mean(au_ts)) / np.std(au_ts)
    dmi_ts_std = (dmi_ts - np.mean(dmi_ts)) / np.std(dmi_ts)
    n34_ts_std = (n34_ts - np.mean(n34_ts)) / np.std(n34_ts)
    SWIMS_ts_std = (SWIMS_ts - np.mean(SWIMS_ts)) / np.std(SWIMS_ts)

    #record the value of the milky sea observations
    ms_ob_vals = []
    ms_ob_vals_std = []
    for i in range(len(data_vector[0])):
        ms_ind = np.where(data_vector[3] == dt.datetime(data_vector[0][i].year,data_vector[0][i].month,1))
        ms_ob_vals.append(SWIMS_ts[ms_ind])
        ms_ob_vals_std.append(SWIMS_ts_std[ms_ind])

    #get the top 10 time periods
    top10 = tsm.identify_top_N_time_periods(SWIMS_ts,data_vector[3],10)

    #ax0 is the SWIMS from 1960-1990
    ax0.plot(data_vector[3],SWIMS_ts,color = 'k',linewidth = 2,label = 'SWIMS')
    ax0.set_xlim(dt.datetime(1960,1,1),dt.datetime(1990,1,1))
    ax0.set_ylim(-10,10)
    ax0.axhline(0,color = 'k',alpha = 1,linestyle = ':')
    ax01_hlines = [-10,-8,-6,-4,-2,2,4,6,8,10]
    for ah in ax01_hlines:
        ax0.axhline(ah,color = 'k',alpha = 0.3)
    ax0.set_xticks([dt.datetime(1960,1,1),dt.datetime(1965,1,1),dt.datetime(1970,1,1),dt.datetime(1975,1,1),dt.datetime(1980,1,1),dt.datetime(1985,1,1),dt.datetime(1990,1,1)])
    ax0.set_xticklabels(['1960','1965','1970','1975','1980','1985','1990'])
    ax0.set_ylabel('SWIMS Value',fontsize = 13)

    #ax1 is the SWIMS from 1990-2024
    ax1.plot(data_vector[3],SWIMS_ts,color = 'k',linewidth = 2,label = 'SWIMS')
    ax1.set_xlim(dt.datetime(1990,1,1),dt.datetime(2024,1,1))
    ax1.set_ylim(-10,10)
    ax1.axhline(0,color = 'k',alpha = 1,linestyle = ':')
    for ah in ax01_hlines:
        ax1.axhline(ah,color = 'k',alpha = 0.3)
    ax1.set_xticks([dt.datetime(1990,1,1),dt.datetime(1995,1,1),dt.datetime(2000,1,1),dt.datetime(2005,1,1),dt.datetime(2010,1,1),dt.datetime(2015,1,1),dt.datetime(2020,1,1)])
    ax1.set_xticklabels(['1990','1995','2000','2005','2010','2015','2020'])
    ax1.set_ylabel('SWIMS Value',fontsize = 13)

    #plot the observations and top 10 time periods
    for i in range(len(data_vector[0])):
        if data_vector[0][i].year >= 1950:
            ax0.plot([data_vector[0][i],data_vector[0][i]],[0.1,11],color = plt.cm.gist_rainbow([(i)/len(data_vector[0])]),alpha = 0.6, linewidth = 4,zorder = 1)
            ax1.plot([data_vector[0][i],data_vector[0][i]],[0.1,11],color = plt.cm.gist_rainbow([(i)/len(data_vector[0])]),alpha = 0.6, linewidth = 4,zorder = 1)
    for i in range(len(top10)):
        ax0.axvspan(top10[i][0]+dt.timedelta(days = -30),top10[i][-1]+dt.timedelta(days = 30),ymin = 0,ymax = 0.5,color = 'gray',alpha = 0.6)
        ax1.axvspan(top10[i][0]+dt.timedelta(days = -30),top10[i][-1]+dt.timedelta(days = 30),ymin = 0,ymax = 0.5,color = 'gray',alpha = 0.6)

    #ax2 is the histogram of values for the time series
    ax2.hist(SWIMS_ts_std,bins = np.arange(-4,4.25,0.25),rwidth = 0.8, color = 'k')
    ax2.set_ylim(0,110)
    ax2.set_yticks(np.arange(0,120,15))
    for ah in np.arange(0,120,15):
        ax2.axhline(ah,color ='k',alpha = 0.3)
    for i in range(len(ms_ob_vals_std)):
        ax2.plot([ms_ob_vals_std[i],ms_ob_vals_std[i]],[95,120],color = plt.cm.gist_rainbow([(i)/len(ms_ob_vals_std)]),zorder = 6, linewidth = 4, alpha = 0.6)
    ax2.set_xlabel('Standard Deviations of Hindcast SWIMS',fontsize = 13)
    ax2.set_ylabel('Count',fontsize = 13)
    ax2.text(-4.25,100,f'MS OB Mean Std. Dev.: {np.mean(ms_ob_vals_std):.02f}')
    ax2.text(-4.25,94,f'MS OB Mean Value: {np.mean(ms_ob_vals):.02f}')
    

    #ax3 is the violin plot
    vp = ax3.violinplot([dmi_weights,sc_weights,au_weights,n34_weights],showmedians=True,showextrema=True,showmeans=True)
    v_color_list = ['#FA8484','#84E57D','#FDA9E3','#0FB3FD']
    for i in range(len(vp['bodies'])):
        vp['bodies'][i].set_facecolor(v_color_list[i])
        vp['bodies'][i].set_edgecolor(None)
        vp['bodies'][i].set_alpha(1)
        vp['bodies'][i].set_zorder(5)

    for partname in ('cbars','cmins','cmaxes','cmedians','cmeans'):
        v = vp[partname]
        v.set_edgecolor('k')
        v.set_linewidth(2.5)
        v.set_zorder(6)
        v.set_linestyle(':')

    vp['cmedians'].set_linestyle('-')
    vp['cmeans'].set_linestyle('-.')
    vp['cbars'].set_linestyle('-')
    vp['cbars'].set_linewidth(2)

    ax3.plot([],[],linestyle = ':',linewidth = 1.5,label = 'Extrema',color = 'k')
    ax3.plot([],[],linewidth = 2,label = 'Median',color = 'k')
    ax3.plot([],[],linewidth = 2,label = 'Mean',color = 'k',linestyle = '-.')
    ax3.legend(loc = 'best',framealpha = 1)
    ax3.grid(color = 'k',alpha = 0.1,zorder = 1)
    ax3.set_xticks([1,2,3,4])
    ax3.set_xticklabels(['Dipole Mode\nIndex','Seasonal Cycle','AUSMI','Niño 3.4'],fontsize = 12)
    ax3.set_ylim(-3.4,3.4)
    ax3.set_ylabel('Parameter Weight Value',fontsize = 13)

    #add the weight means below each violin
    ax3.text(0.775,0.5,f'$\mu$ = {np.mean(dmi_weights):0.2f}')
    ax3.text(1.775,0.7,f'$\mu$ = {np.mean(sc_weights):0.2f}')
    ax3.text(2.775,-1.8,f'$\mu$ = {np.mean(au_weights):0.2f}')
    ax3.text(3.775,-1.9,f'$\mu$ = {np.mean(n34_weights):0.2f}')

    #add titles to the plots
    ax0.set_title('Hindcast SWIMS Time Series for Mean Parameter Set (1960-1990)',fontsize = 13)
    ax1.set_title('Hindcast SWIMS Time Series for Mean Parameter Set (1990-2024)',fontsize = 13)
    ax2.set_title('Hindcast SWIMS Distribution\nfor Mean Parameter Set',fontsize = 13)
    ax3.set_title('Distributions of Parameter Set Values\n(N = 21)',fontsize = 13)
    
    #adjust subplot spacing
    plt.subplots_adjust(hspace = 0.3)

    #add panel labels
    ax0.text(dt.datetime(1960,1,1),10.5,'A.',fontsize = 13)
    ax1.text(dt.datetime(1990,1,1),10.5,'B.',fontsize = 13)
    ax2.text(-4.4,112,'C.',fontsize = 13)
    ax3.text(0.55,3.5,'D.',fontsize = 13)

    plt.savefig('./FIGURES/FIGURE_3.png',dpi = 500, bbox_inches = 'tight')
    plt.savefig('./FIGURES/FIGURE_3.jpg',dpi = 500, bbox_inches = 'tight')


    plt.close()


    return None

if os.path.exists('./FIGURES/FIGURE_3.png') and os.path.exists('./FIGURES/FIGURE_3.jpg'):
    print('FIGURE 3 FOUND! MOVING TO FIGURE 4...')
else:
    fig3_data_vector = get_SWIMS_plot_data(ausmi_file,dmi_file,n34_file,db_file)
    make_figure_3('./DATA/TIMESERIES/020.txt',fig3_data_vector)

###### FIGURE 4 ######
def load_wv_ims(wv_im_folder:str) -> list:
    '''
        Loads in the NASA Worldview DNB images of the 2017 Milky Sea Event.

        Parameters:
            wv_im_folder (str): The folder containing the images provided
                alongside this code
        
        Returns:
            wv_ims (list): A list containing the opened images as
                PIL Image objects
    '''

    images = sorted(glob.glob(wv_im_folder + '*.png'))[2:-2]
    wv_ims = [Image.open(im) for im in images]

    return wv_ims

def contrast_boost_block(im:Image,lower_thresh:int,upper_thresh:int,
                         x_start:int,x_end:int,y_start:int,y_end:int) -> np.ndarray:
    '''
        Given a PIL Image boosts values between a particular threshold to
        a value of 255 within a defined box.

        Parameters:
            im (PIL.Image): The Image to boost the contrast of
            lower_thresh (int): The minimum pixel brightness of the band of interest
            upper_thresh (int): The maximum pixel brightness of the band of interest
            x_start (int): The beginning x coordinate of the bounding box
            x_end (int): The ending x coordinate of the bounding box
            y_start (int): The beginning y coordinate of the bounding box
            y_end (int): The ending y coordinate of the bounding box
        
        Returns:
            boosted_im (np.ndarray): The contrast boosted image as a numpy array
    '''

    #convert from image to numpy array
    im_array = np.asarray(im)[:,:,0]
    boosted_im = np.copy(im_array)

    flat_im = im_array.flatten()
    lower_inds = np.where(flat_im >= lower_thresh)
    upper_inds = np.where(flat_im <= upper_thresh)
    filter_inds = np.intersect1d(lower_inds,upper_inds)
    flat_im[filter_inds] = 255

    reshaped_im = np.reshape(flat_im,im_array.shape)

    boosted_im[x_start:x_end,y_start:y_end] = reshaped_im[x_start:x_end,y_start:y_end]

    return boosted_im

def make_figure_4(wv_im_folder:str) -> None:
    '''
        Given the folder containing the worldview images of the Java 2017
        milky sea event produce Figure 4 and save it as botha png and jpg

        Parameters:
            wv_im_folder (str): The folder containing the images

        Returns:
            None
    '''

    #get the images loaded and ready
    wv_ims = load_wv_ims(wv_im_folder)
    lts = [30,40,55,30,30,30]
    uts = [95,95,95,40,50,50]
    xs = [100,100,100,120,100,100]
    xe = [200,200,200,220,200,200]
    ys = [250,250,300,300,250,250]
    ye = [400,400,450,450,400,400]
    boosted_ims = []
    for i in range(len(wv_ims)):
        boosted_ims.append(contrast_boost_block(wv_ims[i],lts[i],uts[i],xs[i],xe[i],ys[i],ye[i]))

    unedited_ims = [np.asarray(im)[:,:,0] for im in wv_ims]

    #make the figure
    fig,ax = plt.subplots(3,2,figsize = (10,11))

    #set the colormap
    cm = 'binary_r'

    #make the rectangles
    r00 = patches.Rectangle((250,80),120,120,linewidth = 4, edgecolor = 'r',facecolor = 'none')
    r01 = patches.Rectangle((250,80),120,120,linewidth = 4, edgecolor = 'r',facecolor = 'none')
    r10 = patches.Rectangle((270,80),120,120,linewidth = 4, edgecolor = 'r',facecolor = 'none')
    r11 = patches.Rectangle((270,80),120,120,linewidth = 4, edgecolor = 'r',facecolor = 'none')
    r20 = patches.Rectangle((300,85),120,120,linewidth = 4, edgecolor = 'r',facecolor = 'none')
    r21 = patches.Rectangle((300,85),120,120,linewidth = 4, edgecolor = 'r',facecolor = 'none')

    #row 0 is August 20th
    im00 = ax[0,0].imshow(unedited_ims[0],cmap = cm)
    ax[0,1].imshow(boosted_ims[0],cmap = cm)
    ax[0,0].add_patch(r00)
    ax[0,1].add_patch(r01)

    #row 1 is August 21st
    ax[1,0].imshow(unedited_ims[1],cmap = cm)
    ax[1,1].imshow(boosted_ims[1],cmap = cm)
    ax[1,0].add_patch(r10)
    ax[1,1].add_patch(r11)

    #row 2 is August 22nd
    ax[2,0].imshow(unedited_ims[2],cmap = cm)
    ax[2,1].imshow(boosted_ims[2],cmap = cm)
    ax[2,0].add_patch(r20)
    ax[2,1].add_patch(r21)

    #add titles to the plots
    ax[0,0].set_title('Unedited VIIRS DNB Image\nAug. 20th, 2017')
    ax[0,1].set_title('Brightness Boosted VIIRS DNB Image\nAug. 20th, 2017')
    ax[1,0].set_title('Unedited VIIRS DNB Image\nAug. 21st, 2017')
    ax[1,1].set_title('Brightness Boosted VIIRS DNB Image\nAug. 21st, 2017')
    ax[2,0].set_title('Unedited VIIRS DNB Image\nAug. 22nd, 2017')
    ax[2,1].set_title('Brightness Boosted VIIRS DNB Image\nAug. 22nd, 2017')

    #add the colorbar
    cax0 = fig.add_axes([0.2, 0.03, 0.6, 0.02])
    cb0 = fig.colorbar(im00, cax=cax0, orientation='horizontal')
    cb0.set_label(label = 'Pixel Brightness',fontsize = 12)
    cb0.set_ticks([1,50,100,150,200,255])
    cb0.set_ticklabels(['0','50','100','150','200','255'])

    #add the proper ticks
    for row in ax:
        for item in row:
            item.set_yticks([0,170,340])
            item.set_yticklabels(['8$^o$S','9$^o$S','10$^o$S'])
            item.set_xticks([0,568//2,568])
            item.set_xticklabels(['112$^o$E','114$^o$E','116$^o$E'])


    plt.savefig('./FIGURES/FIGURE_4.png',dpi = 500,bbox_inches = 'tight')
    plt.savefig('./FIGURES/FIGURE_4.jpg',dpi = 500,bbox_inches = 'tight')

    plt.close()

    return None

if os.path.exists('./FIGURES/FIGURE_4.png') and os.path.exists('./FIGURES/FIGURE_4.jpg'):
    print('FIGURE 4 FOUND! MOVING TO FIGURE 5...')
else:
    make_figure_4(worldview_dnb_imgs)

###### FIGURE 5 ######
def load_viirs_chla(viirs_chla_folder:str,viirs_chla_clim_folder:str) -> tuple[np.ndarray]:
    '''
        Given the folder containing the VIIRS Chlorophyll-a data files load
        them in and process them to be used for the correlation map.

        Parameters:
            viirs_chla_folder (str): The folder containing the data files
            viirs_chla_clim_folder (str): The folder containing the climatology
                data files, used to impute missing data

        Returns:
            chla_dates (np.ndarray): Array containing the date information
                for the viirs chla files
            chla_lats (np.ndarray): Array containing the latitude information
                for the viirs chla files
            chla_lons (np.ndarray): Array containing the longitude information
                for the viirs chla files
            chla_data (np.ndarray): Array containing the data for the viirs
                chla files
    '''

    #load in the chlorophyll data
    chla_files = sorted(glob.glob(viirs_chla_folder + '*.nc'))
    chla_lats = Dataset(chla_files[0]).variables['lat'][:]
    chla_lons = Dataset(chla_files[0]).variables['lon'][:]
    chla_data = np.empty((len(chla_files),len(chla_lats),len(chla_lons)))
    chla_dates = np.array([dt.datetime.strptime(cf.split('.')[1].split('_')[0],'%Y%m%d') for cf in chla_files])
    for i in range(len(chla_files)):
        chla_data[i,:,:] = ma.getdata(Dataset(chla_files[i]).variables['chlor_a'][:])

    #load in the climatology data
    chla_clim_files = sorted(glob.glob(viirs_chla_clim_folder + '*.nc'))
    clim_lons = Dataset(chla_clim_files[0]).variables['lon'][6720:7320]
    clim_lats = Dataset(chla_clim_files[0]).variables['lat'][2160:2640]
    clim_data = np.empty((12,clim_lats.shape[0],clim_lons.shape[0]))
    for i in range(12):
        clim_data[i] = ma.getdata(Dataset(chla_clim_files[i]).variables['Chl_a'][2160:2640,6720:7320])

    #fill in land with nan values
    clim_data[np.where(clim_data <= -9999)] = np.nan
    for i in range(len(chla_lons)):
        for j in range(len(chla_lats)):
            if globe.is_land(chla_lats[j],chla_lons[i]):
                chla_data[:,j,i] = np.nan

    #undo log scaling on the climatology
    clim_data = 10**clim_data

    #imput missing data for the chlorophyll
    for i in range(chla_data.shape[0]):
        for j in range(chla_data.shape[1]):
            for k in range(chla_data.shape[2]):
                if chla_data[i,j,k] <= -9999 and not np.isnan(chla_data[i,j,k]):
                    chla_data[i,j,k] = clim_data[chla_dates[i].month-1,j,k]
    

    return chla_dates,chla_lats,chla_lons,chla_data

def load_cmems_salinity(cmems_sal_file:str) -> tuple[np.ndarray]:
    '''
        Given the file containing the cmems salinity data load the data in
        and process it to be used for the correlation map.

        Parameters:
            cmems_sal_file (str): The file containing the salinity data

        Returns:
            cmems_dates (np.ndarray): Array containing the date information
                for the salinity data
            cmems_lats (np.ndarray): Array containing the latitude information
                for the salinity data
            cmems_lons (np.ndarray): Array containing the longitude information
                for the salinity data
            cmems_salinity (np.ndarray): Array containing the salinity data
    '''

    cmems_salinity = ma.getdata(Dataset(cmems_sal_file).variables['so'][:,:12,:,:])
    cmems_lats = Dataset(cmems_sal_file).variables['latitude'][:]
    cmems_lons = Dataset(cmems_sal_file).variables['longitude'][:]
    cmems_time = Dataset(cmems_sal_file).variables['time'][:] #hours since 1950-01-01
    cmems_dates = np.array([dt.datetime(1950,1,1) + dt.timedelta(hours = h) for h in cmems_time])

    #clean bad data
    cmems_salinity[np.where(cmems_salinity <= -9999)] = np.nan

    return cmems_dates,cmems_lats,cmems_lons,cmems_salinity

def load_cmems_u(cmems_u_file:str) -> tuple[np.ndarray]:
    '''
        Given the file containing the cmems zonal current data load the data
        in and process it to be used for the correlation map.

        Parameters:
            cmems_u_file (str): The file containing the CMEMS zonal current data

        Returns:
            cmems_dates (np.ndarray): Array containing the date information
                for the zonal current data
            cmems_lats (np.ndarray): Array containing the latitude information
                for the zonal current data
            cmems_lons (np.ndarray): Array containing the longitude information
                for the zonal current data
            cmems_u (np.ndarray): Array containing the zonal current data
    '''
    cmems_u = ma.getdata(Dataset(cmems_u_file).variables['uo'][:,:12,:,:])
    cmems_lats = Dataset(cmems_u_file).variables['latitude'][:]
    cmems_lons = Dataset(cmems_u_file).variables['longitude'][:]
    cmems_time = Dataset(cmems_u_file).variables['time'][:] #hours since 1950-01-01
    cmems_dates = np.array([dt.datetime(1950,1,1) + dt.timedelta(hours = h) for h in cmems_time])

    #clean bad data
    cmems_u[np.where(cmems_u <= -9999)] = np.nan

    return cmems_dates,cmems_lats,cmems_lons,cmems_u

def load_cmems_v(cmems_v_file:str) -> tuple[np.ndarray]:
    '''
        Given the file containing the cmems meridional current data load the data
        in and process it to be used for the correlation map.

        Parameters:
            cmems_v_file (str): The file containing the CMEMS meridional current data

        Returns:
            cmems_dates (np.ndarray): Array containing the date information
                for the meridional current data
            cmems_lats (np.ndarray): Array containing the latitude information
                for the meridional current data
            cmems_lons (np.ndarray): Array containing the longitude information
                for the meridional current data
            cmems_v (np.ndarray): Array containing the meridional current data
    '''

    cmems_v = ma.getdata(Dataset(cmems_v_file).variables['vo'][:,:12,:,:])
    cmems_lats = Dataset(cmems_v_file).variables['latitude'][:]
    cmems_lons = Dataset(cmems_v_file).variables['longitude'][:]
    cmems_time = Dataset(cmems_v_file).variables['time'][:] #hours since 1950-01-01
    cmems_dates = np.array([dt.datetime(1950,1,1) + dt.timedelta(hours = h) for h in cmems_time])

    #clean bad data
    cmems_v[np.where(cmems_v <= -9999)] = np.nan

    return cmems_dates,cmems_lats,cmems_lons,cmems_v

def load_era5_10m_winds(era5_10m_file:str) -> tuple[xr.Dataset]:
    '''
        Given the file containing the ERA5 10-meter wind data load in the
        data and process it to be used in the correlation maps.

        Parameters:
            era5_10m_file (str): The file containing the 10-meter wind data
            from ERA5

        Returns:
            era5_dataset (xr.Dataset): An xarray dataset containing the ERA5 data
    '''

    era5_10m_ds = xr.open_dataset(era5_10m_file)
    era5_10m_ds['tot_wind'] = np.sqrt(era5_10m_ds['u10']**2 + era5_10m_ds['v10']**2)

    for i in range(era5_10m_ds['tot_wind'].shape[1]):
        for j in range(era5_10m_ds['tot_wind'].shape[2]):
            if globe.is_land(era5_10m_ds['latitude'].values[i],era5_10m_ds['longitude'].values[j]):
                era5_10m_ds['tot_wind'].values[:,i,j] = np.nan
                era5_10m_ds['u10'][:,i,j] = np.nan
                era5_10m_ds['v10'][:,i,j] = np.nan

    era5_dates = np.array([dt.datetime.strptime(str(date),'%Y-%m-%dT%H:%M:%S.000000000') for date in era5_10m_ds['valid_time'].values])
    era5_u = era5_10m_ds['u10'].values
    era5_v = era5_10m_ds['v10'].values
    era5_tot = era5_10m_ds['tot_wind'].values
    era5_lats = era5_10m_ds['latitude'].values
    era5_lons = era5_10m_ds['longitude'].values    

    return era5_dates,era5_lats,era5_lons,era5_u,era5_v,era5_tot

def make_SWIMS_time_series(tsm_file:str,au_file:str,dmi_file:str,
                          n34_file:str,db_file:str) -> tuple[np.ndarray]:
    '''
        Makes the SWIMS time series to correlate with the other datasets.

        Parameters:
            tsm_file (str): The file created by TimeSeriesMaker.py that corresponds
                to the best performing SWIMS model
            au_file (str): The file containing the AUSMI data
            dmi_file (str): The file containing the DMI data
            n34_file (str): The file containing the Niño 3.4 data
            db_file (str): File containing the Milky Sea database
        
        Returns:
            SWIMS_dates (np.ndarray): The dates for the SWIMS time series
            SWIMS_data (np.ndarray): The constructed SWIMS time series
    '''

    dmi_weights, sc_weights, au_weights, n34_weights,_ = load_tsm_file(tsm_file)

    data_vector = get_SWIMS_plot_data(au_file,dmi_file,n34_file,db_file)

    au_ts = np.mean(au_weights) * data_vector[2]
    dmi_ts = np.mean(dmi_weights) * data_vector[4]
    sc_ts = np.mean(sc_weights) * data_vector[6]
    n34_ts = np.mean(n34_weights) * data_vector[8]
    SWIMS_data = au_ts + dmi_ts + sc_ts + n34_ts

    SWIMS_dates = np.copy(data_vector[3])


    return SWIMS_dates,SWIMS_data

def prep_time_series_data(target_dates:np.ndarray,time_series_dates:np.ndarray,
                          time_series_data:np.ndarray) -> tuple[np.ndarray]:
    '''
        Makes the time series data match the given array of target dates in time
        so that it can be used for correlation.

        Parameters:
            target_dates (np.ndarray): The dates to make the time series data match
            time_series_dates (np.ndarray): The dates for time_series_data
            time_series_data (np.ndarray): The time series data of interest

        Returns:
            matched_time_series_dates (np.ndarray): The dates for time_series_data
                trimmed to match the target dates
            matched_time_series_data (np.ndarray): The data from time_series_data
                trimmed to match the span of the data that pairs with target_dates
    '''

    matched_time_series_dates,matched_time_series_data = tsm.grab_data_past_date(time_series_dates,time_series_data,target_dates[0])
    matched_time_series_dates,matched_time_series_data = tsm.grab_data_upto_date(matched_time_series_dates,matched_time_series_data,target_dates[-1])

    return matched_time_series_dates,matched_time_series_data

def scipy_pearson_r(map_data:np.ndarray,time_series_data:np.ndarray) -> tuple[np.ndarray]:
    '''
        Given a map of data in the form of (time, space_1,space_2) and a time series
        get the correlation at each pixel as well as the p-value using the Scipy
        package's pearsonr function.

        Parameters:
            map_data (np.ndarray): An array containing the 3-D map data
            time_series_data (np.ndarray): A 1-D time series array

        Returns:
            pixel_corr_map (np.ndarray): The correlation map of time_series_data with
            map_data at each pixel
            pixel_pval_map (np.ndarray): The associated map of p-values for pixel_corr_map
    '''

    #make empty arrays to hold the data
    pixel_corr_map = np.empty((map_data.shape[1],map_data.shape[2]))
    pixel_pval_map = np.empty((map_data.shape[1],map_data.shape[2]))

    #fill the arrays with the calculated values or nans
    for i in range(map_data.shape[1]):
        for j in range(map_data.shape[2]):
            if np.sum(np.isnan(map_data[:,i,j])) == 0:
                _,p = st.pearsonr(map_data[:,i,j],time_series_data)
                corr = np.corrcoef(map_data[:,i,j],time_series_data)[0,1]
                pixel_corr_map[i,j] = corr
                pixel_pval_map[i,j] = p
            else:
                pixel_corr_map[i,j] = np.nan
                pixel_pval_map[i,j] = np.nan

    return pixel_corr_map,pixel_pval_map

def WilksFDR_test(pvalue_map:np.ndarray,alpha:float) -> np.ndarray:
    '''
        Perform the False Discovery Rate test of Wilks 2016 to account for
        the number of statistical samples taken by correlating across
        the entire area of interest.

        Parameters:
            pvalue_map (np.ndarray): A map of calculated p-values for the correlations
            alpha (float): The desired significance level before account for FDR

        Returns:
            sig_map (np.ndarray): A map of where the correlations are significant
    '''

    #flatten the pvalue map and sort it
    pvalue_flat = pvalue_map.flatten()
    pvalue_asc_sort_inds = np.argsort(pvalue_flat)
    pvalue_asc_sort = pvalue_flat[pvalue_asc_sort_inds]

    #calculate P_FDR
    P_FDR = -9999
    for i in range(len(pvalue_asc_sort)):
        if pvalue_asc_sort[i] <= ((i+1)/(len(pvalue_asc_sort)-np.sum(np.isnan(pvalue_map))))*alpha:
            P_FDR = pvalue_asc_sort[i]

    #make the binary map
    sig_map = np.zeros(pvalue_map.shape)
    sig_map[np.where(pvalue_map <= P_FDR)] = 1

    return sig_map

def significant_correlation_map(map_data:np.ndarray,time_series_data:np.ndarray,alpha:float) -> np.ndarray:
    '''
        Given a map of data, a time series, and a confidence level to exceed
        return a map of significant correlations after accounting for the false
        rate using the methodology of Wilks (2016).

        Parameters:
            map_data (np.ndarray): A map of data in the form (time,lat,lon)
            time_series_data (np.ndarray): A 1-D time series to correlate
                with map_data
            alpha (float): The confidence level to exceed

        Returns:
            sig_corr_map (np.ndarray): A map of correlations that are significant
                at a level of desired alpha after accounting for the FDR
    '''

    corr_map,p_value_map = scipy_pearson_r(map_data,time_series_data)
    sig_map = WilksFDR_test(p_value_map,alpha)

    sig_corr_map = np.copy(corr_map)
    sig_corr_map[np.where(sig_map == 0)] = np.nan

    return sig_corr_map

def make_figure_5(corr_map_vector:list,lons_vector:list,
                  lats_vector:list) -> None:
    '''
        Produces figure 5 and saves it as both a PNG and a JPG.

        Parameters:
            corr_map_vector (list): A list containing the calculated
                significant correlation maps
            lons_vector (list): A list containing the longitude data
                for the correlation maps in corr_map_vector
            lats_vector (list): A list containing the latitude data
                for the correlation maps in corr_map_vector

        Returns:
            None
    '''

    #make the figure and axes
    fig,ax = plt.subplots(2,4,figsize = (16,7),subplot_kw={'projection':ccrs.PlateCarree()})

    #settings for the figure
    fig_levs = np.arange(-1,1.01,0.1)
    con_linestyles = [':',':',':',':',':',':',':',':',':',':','-.','-','-','-','-','-','-','-','-','-','-']
    step_size = 10
    color_list = ["#007FB6","#FFFFFF",'#AE0123']
    cm = LinearSegmentedColormap.from_list(
        'custom_cmap',color_list, N = len(fig_levs)
    )
    con_colors = 'k'
    coast_col = 'k'

    #ax00 is sst correlation
    cf00 = ax[0,0].contourf(lons_vector[0],lats_vector[0],corr_map_vector[0],levels = fig_levs,cmap = cm)
    c00 = ax[0,0].contour(lons_vector[0],lats_vector[0],corr_map_vector[0],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[0,0].clabel(c00,inline = True, fontsize = 10)

    #ax01 is chloraphyll-a correlation
    cf01 = ax[0,1].contourf(lons_vector[1][::step_size],lats_vector[1][::step_size],corr_map_vector[1][::step_size,::step_size],levels = fig_levs,cmap = cm)
    c01 = ax[0,1].contour(lons_vector[1][::step_size],lats_vector[1][::step_size],corr_map_vector[1][::step_size,::step_size],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[0,1].clabel(c01,inline = True, fontsize = 10)

    #ax02 is salinity correlation
    cf02 = ax[0,2].contourf(lons_vector[2],lats_vector[2],corr_map_vector[2],levels = fig_levs,cmap = cm)
    c02 = ax[0,2].contour(lons_vector[2],lats_vector[2],corr_map_vector[2],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[0,2].clabel(c02,inline = True, fontsize = 10)

    #ax03 is current velocity correlation
    cf03 = ax[0,3].contourf(lons_vector[3],lats_vector[3],corr_map_vector[3],levels = fig_levs,cmap = cm)
    c03 = ax[0,3].contour(lons_vector[3],lats_vector[3],corr_map_vector[3],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[0,3].clabel(c03,inline = True, fontsize = 10)

    #ax10 is total 10-meter wind speed correlation
    cf10 = ax[1,0].contourf(lons_vector[4],lats_vector[4],corr_map_vector[4],levels = fig_levs,cmap = cm)
    c10 = ax[1,0].contour(lons_vector[4],lats_vector[4],corr_map_vector[4],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[1,0].clabel(c10,inline = True, fontsize = 10)

    #ax11 is directional meridional wind correlation
    cf11 = ax[1,1].contourf(lons_vector[5],lats_vector[5],corr_map_vector[5],levels = fig_levs,cmap = cm)
    c11 = ax[1,1].contour(lons_vector[5],lats_vector[5],corr_map_vector[5],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[1,1].clabel(c11,inline = True, fontsize = 10)

    #ax12 is directonal zonal wind speed
    cf12 = ax[1,2].contourf(lons_vector[6],lats_vector[6],corr_map_vector[6],levels = fig_levs,cmap = cm)
    c12 = ax[1,2].contour(lons_vector[6],lats_vector[6],corr_map_vector[6],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[1,2].clabel(c12,inline = True, fontsize = 10)

    #ax13 is absolute zonal wind speed
    cf13 = ax[1,3].contourf(lons_vector[7],lats_vector[7],corr_map_vector[7],levels = fig_levs,cmap = cm)
    c13 = ax[1,3].contour(lons_vector[7],lats_vector[7],corr_map_vector[7],levels = fig_levs,linestyles = con_linestyles,colors = 'k')
    ax[1,3].clabel(c13,inline = True, fontsize = 10)

    #add features common to each panel
    for row in ax:
        for item in row:
            #ticks
            item.set_xticks([100,105,110,115,120])
            item.set_xticklabels(['100$^o$E','105$^o$E','110$^o$E','115$^o$E','120$^o$E'])
            item.set_yticks([-20,-15,-10,-5])
            item.set_yticklabels(['20$^o$S','15$^o$S','10$^o$S','5$^o$S'])
            #limits of the plot
            item.set_xlim(100,120)
            item.set_ylim(-20,-5)
            #coastline
            item.coastlines(color = coast_col,alpha = 0.5,zorder= 7)
            #land coloration
            item.add_feature(cfeature.LAND,facecolor = "#A4A4A4",zorder = 5)
            #background coloration for NaN values
            item.set_facecolor("#BABABA")

    #add in the colorbar
    cax = fig.add_axes([0.1,0.06,0.8,0.03])
    cb = fig.colorbar(cf00,cax = cax, orientation = 'horizontal')
    cb.set_ticks(np.arange(-1,1.2,0.2))
    cb.set_label('Correlation',fontsize = 13)
    
    #add titles to the subplots
    ax[0,0].set_title('OISSTv2.1 SST')
    ax[0,1].set_title('VIIRS Chl-a')
    ax[0,2].set_title('CMEMS Salinity')
    ax[0,3].set_title('CMEMS Current Velocity')
    ax[1,0].set_title('ERA5 10-Meter\nWind Speed')
    ax[1,1].set_title('ERA5 10-Meter\nDirectional Meridional Wind Speed')
    ax[1,2].set_title('ERA5 10-Meter\nDirectional Zonal Wind Speed')
    ax[1,3].set_title('ERA5 10-Meter\nAbsolute Zonal Wind Speed')

    #add overall plot title
    fig.suptitle('Hindcast SWIMS Correlation with Environmental Variables',fontsize = 14)

    #adjust subplots
    plt.subplots_adjust(bottom = 0.05,hspace = -0.3, top = 1)

    #save the figure
    plt.savefig('./FIGURES/FIGURE_5.png',dpi = 500, bbox_inches = 'tight')
    plt.savefig('./FIGURES/FIGURE_5.jpg',dpi = 500, bbox_inches = 'tight')

    plt.close()

    return None

if os.path.exists('./FIGURES/FIGURE_5.png') and os.path.exists('./FIGURES/FIGURE_5.jpg'):
    print('FIGURE 5 FOUND! MOVING TO FIGURE 7...')
else:
    #load in the data for the correlation maps
    chla_dates,chla_lats,chla_lons,chla_data = load_viirs_chla(viirs_chla_file,viirs_chla_clim_file)
    era5_dates,era5_lats,era5_lons,era5_u,era5_v,era5_tot = load_era5_10m_winds(era5_10m_file)
    cmems_dates,cmems_lats,cmems_lons,cmems_sal = load_cmems_salinity(cmems_sal_file)
    _,_,_,cmems_u = load_cmems_u(cmems_u_file)
    _,_,_,cmems_v = load_cmems_v(cmems_v_file)
    oisst_lats,oisst_lons,oisst_dates,oisst_data = load_OISSTv2_data(oisstv2_file)
    SWIMS_dates,SWIMS_data = make_SWIMS_time_series('./DATA/TIMESERIES/020.txt',ausmi_file,dmi_file,n34_file,db_file)
    # Make time series and data arrays match in time
    oisst_corr_dates,oisst_corr_data = tsm.grab_data_before_date(oisst_dates,oisst_data,dt.datetime(2024,1,1))
    chla_corr_dates,chla_corr_data = tsm.grab_data_before_date(chla_dates,chla_data,dt.datetime(2024,1,1))
    era5_corr_dates,era5_corr_u = tsm.grab_data_before_date(era5_dates,era5_u,dt.datetime(2024,1,1))
    _,era5_corr_v = tsm.grab_data_before_date(era5_dates,era5_v,dt.datetime(2024,1,1))
    _,era5_corr_tot = tsm.grab_data_before_date(era5_dates,era5_tot,dt.datetime(2024,1,1))
    cmems_corr_dates,cmems_corr_sal = tsm.grab_data_before_date(cmems_dates,cmems_sal,dt.datetime(2024,1,1))
    _,cmems_corr_u = tsm.grab_data_before_date(cmems_dates,cmems_u,dt.datetime(2024,1,1))
    _,cmems_corr_v = tsm.grab_data_before_date(cmems_dates,cmems_v,dt.datetime(2024,1,1))
    # get SWIMS time series that match the correlation data
    oisst_SWIMS_dates,oisst_SWIMS_data = prep_time_series_data(oisst_corr_dates,SWIMS_dates,SWIMS_data)
    chla_SWIMS_dates,chla_SWIMS_data = prep_time_series_data(chla_corr_dates,SWIMS_dates,SWIMS_data)
    era5_SWIMS_dates,era5_SWIMS_data = prep_time_series_data(era5_corr_dates,SWIMS_dates,SWIMS_data)
    cmems_SWIMS_dates,cmems_SWIMS_data = prep_time_series_data(cmems_corr_dates,SWIMS_dates,SWIMS_data)
    # set the desired alpha
    alpha = 0.05
    # make the correlation maps
    oisst_corr_map = significant_correlation_map(oisst_corr_data,oisst_SWIMS_data,alpha)
    sal_corr_map = significant_correlation_map(np.mean(cmems_corr_sal,axis = 1),cmems_SWIMS_data,alpha)
    curr_corr_map = significant_correlation_map(np.mean(np.sqrt(cmems_corr_u**2 + cmems_corr_v**2),axis = 1),cmems_SWIMS_data,alpha)
    chla_corr_map = significant_correlation_map(chla_corr_data,chla_SWIMS_data,alpha)
    era5_u_corr_map = significant_correlation_map(era5_corr_u,era5_SWIMS_data,alpha)
    era5_abs_u_corr_map = significant_correlation_map(np.abs(era5_corr_u),era5_SWIMS_data,alpha)
    era5_v_corr_map = significant_correlation_map(era5_corr_v,era5_SWIMS_data,alpha)
    era5_tot_corr_map = significant_correlation_map(np.sqrt(era5_corr_u**2 + era5_corr_v**2),era5_SWIMS_data,alpha)
    # make the vectors for Figure 5
    fig5_data_vector = [oisst_corr_map,chla_corr_map,sal_corr_map,curr_corr_map,
                        era5_tot_corr_map,era5_v_corr_map,era5_u_corr_map,era5_abs_u_corr_map]
    fig5_lats_vector = [oisst_lats,chla_lats,cmems_lats,cmems_lats,era5_lats,era5_lats,era5_lats,era5_lats]
    fig5_lons_vector = [oisst_lons,chla_lons,cmems_lons,cmems_lons,era5_lons,era5_lons,era5_lons,era5_lons]
    #make figure 5
    make_figure_5(fig5_data_vector,fig5_lons_vector,fig5_lats_vector)


###### FIGURE 7 ######
def load_cansipsv2_data(cv2_ausmi_file:str,cv2_clim_file:str,
                        cv2_dmi_east_file:str,cv2_dmi_west_file:str,
                        cv2_n34_file:str) -> tuple[np.ndarray]:
    '''
        Load the CanSIPSv2 data from NMME to generate the forecasted
        SWIMS or fSWIMS. Returns the data as X-array data arrays

        Parameters:
            cv2_ausmi_file (str): The file containing the CanSIPSv2
                AUSMI data
            cv2_clim_file (str): The file containing the CanSIPSv2
                SST Climatology Data
            cv2_dmi_east_file (str): The file containing the CanSIPSv2
                data for the DMI East region
            cv2_dmi_west_file (str): The file containing the CanSIPSv2
                data for the DMI West region
            cv2_n34_file (str): The file containing the CanSIPSv2 data
                for the Niño 3.4 region

        Returns:
            ausmi_data (np.ndarray): The AUSMI data produced from CanSIPSv2
                forecast data
            dmi_data (np.ndarray): The DMI data produced from CanSIPSv2
                forecast data
            n34_data (np.ndarray): The Niño 3.4 data produced from CanSIPSv2
                forecast data
    '''

    # Bring in the SST Climatology Dataset, fill in land data with NaNs
    # then trim it for the regions of interest
    sst_clim_ds = xr.open_dataset(cv2_clim_file,decode_times=False)
    
    sst_clim_ds = sst_clim_ds.where(sst_clim_ds.sst > 100)

    sst_clim_dmi_e_ds = sst_clim_ds.sel(X=slice(90,110),Y=slice(-10,0))
    sst_clim_dmi_w_ds = sst_clim_ds.sel(X=slice(50,70),Y = slice(-10,10))
    sst_clim_n34_ds = sst_clim_ds.sel(X=slice(190,240),Y=slice(-5,5))

    #bring in the other datasets
    ausmi_ds = xr.open_dataset(cv2_ausmi_file,decode_times=False)
    dmi_e_ds = xr.open_dataset(cv2_dmi_east_file,decode_times=False)
    dmi_w_ds = xr.open_dataset(cv2_dmi_west_file,decode_times=False)
    n34_ds = xr.open_dataset(cv2_n34_file,decode_times=False)

    #limit the datasets to the forecast periods of interest
    ausmi_ds = ausmi_ds.sel(L=slice(1.5,8.5))
    dmi_e_ds = dmi_e_ds.sel(L = slice(3.5,10.5))
    dmi_w_ds = dmi_w_ds.sel(L = slice(3.5,10.5))
    n34_ds = n34_ds.sel(L = slice(3.5,10.5))

    #make an array containing dates for the various datasets
    ds_dates = np.empty((8,60),dtype = dt.datetime)
    for j in range(len(n34_ds['L'].values)):
        for i in range(len(ausmi_ds['S'].values)):
            val = ausmi_ds['S'].values[i] + n34_ds['L'].values[j] - 0.5
            year_inc = int((val)/12)
            month_inc = int((val)%12)
            date_str = f'{1960+year_inc}-{1+month_inc}-01'
            ds_dates[j,i] = dt.datetime.strptime(date_str,'%Y-%m-%d')

    #get the SST anomalies for the DMI and Niño 3.4 regions
    dmi_e_sst_anoms = np.empty(dmi_e_ds['sst'].values.shape)
    dmi_w_sst_anoms = np.empty(dmi_w_ds['sst'].values.shape)
    n34_sst_anoms = np.empty(n34_ds['sst'].values.shape)

    #calculate the anomalies
    for i in range(dmi_e_sst_anoms.shape[0]):
        for j in range(dmi_e_sst_anoms.shape[2]):
            use_month = int(ds_dates[j,i].month) - 1
            clim_values = sst_clim_dmi_e_ds.sel(L=dmi_e_ds['L'].values[j])['sst'].values[use_month]
            for m in range(dmi_w_sst_anoms.shape[1]):
                dmi_e_sst_anoms[i,m,j,:,:] = dmi_e_ds['sst'].values[i,m,j,:,:] - clim_values

    for i in range(dmi_w_sst_anoms.shape[0]):
        for j in range(dmi_w_sst_anoms.shape[2]):
            use_month = int(ds_dates[j,i].month) - 1
            clim_values = sst_clim_dmi_w_ds.sel(L=dmi_w_ds['L'].values[j])['sst'].values[use_month]
            for m in range(dmi_w_sst_anoms.shape[1]):
                dmi_w_sst_anoms[i,m,j,:,:] = dmi_w_ds['sst'].values[i,m,j,:,:] - clim_values

    for i in range(n34_sst_anoms.shape[0]):
        for j in range(n34_sst_anoms.shape[2]):
            use_month = int(ds_dates[j,i].month) - 1
            clim_values = sst_clim_n34_ds.sel(L=n34_ds['L'].values[j])['sst'].values[use_month]
            for m in range(n34_sst_anoms.shape[1]):
                n34_sst_anoms[i,m,j,:,:] = n34_ds['sst'].values[i,m,j,:,:] - clim_values

    #go from datasets to timeseries of the various indices
    n34_index_preSMA = np.nanmean(n34_sst_anoms,axis = (3,4))
    n34_index = np.empty(n34_index_preSMA.shape)
    n34_index[:] = np.nan
    for i in range(n34_index.shape[1]):
        for j in range(n34_index.shape[2]):
            n34_index[4:,i,j] = np.convolve(n34_index_preSMA[:,i,j],np.ones(5)/5,mode = 'valid')
    
    dmi_index = np.nanmean(dmi_w_sst_anoms,axis = (3,4)) - np.nanmean(dmi_e_sst_anoms,axis = (3,4))

    ausmi_index = np.nanmean(ausmi_ds['ugrd'].values[:,0,:,:,:,:],axis = (3,4))

    #standardize the indices
    for i in range(20):
        for j in range(8):
            ausmi_index[:,i,j] = tsm.standardize_1d(ausmi_index[:,i,j])
            dmi_index[:,i,j] = tsm.standardize_1d(dmi_index[:,i,j])
            n34_index[:,i,j] = tsm.standardize_1d(n34_index[:,i,j])

    return ds_dates,ausmi_index,dmi_index,n34_index

def prep_data_for_figure_7() -> tuple[np.ndarray]:
    '''
        Preps the data needed to make figure 7 and returns everything needed
        to produce figure 7

        Parameters:
            None
            
        Returns:
            cv2_dates: The date information for the CanSIPSv2 data
            cv2_SWIMS: The calculated pSWIMS for the CanSIPSv2 data for each ensemble member
            cv2_mean_SWIMS: The ensmeble mean of cv2_SWIMS
            num_exceeding: How many ensemble members exceed the 4.29 pSWIMS threshold
    '''

    #load in the data from CanSIPSv2
    cv2_dates,cv2_ausmi,cv2_dmi,cv2_n34 = load_cansipsv2_data(cansipsv2_ausmi_file,cansipsv2_sst_clim_file,cansipsv2_dmi_east_file,cansipsv2_dmi_west_file,cansipsv2_n34_file)

    #load in the weights from the TSM file
    dmi_weights, sc_weights, au_weights, n34_weights,num_ver = load_tsm_file('./DATA/TIMESERIES/020.txt')

    #construct the seasonal cycle data
    java_seasonal_cycle = np.array([0,0,1,0,0,1,6,26,7,5,1,0],dtype = float)
    java_seasonal_cycle /= np.sum(java_seasonal_cycle)
    java_seasonal_cycle /= np.max(java_seasonal_cycle)

    SWIMS_dates,SWIMS_data = make_SWIMS_time_series('./DATA/TIMESERIES/020.txt',ausmi_file,dmi_file,n34_file,db_file)

    cv2_sc = np.empty(cv2_dates.shape)
    for i in range(cv2_dates.shape[0]):
        for j in range(cv2_dates.shape[1]):
            cv2_sc[i,j] = java_seasonal_cycle[cv2_dates[i,j].month - 1]

    #calculate the SWIMS for the CanSIPSv2 data
    cv2_SWIMS = np.empty(cv2_ausmi.shape) # S, M, L
    cv2_mean_SWIMS = np.empty((cv2_SWIMS.shape[0],cv2_SWIMS.shape[2])) # S, L

    for i in range(cv2_SWIMS.shape[1]):
        for j in range(cv2_SWIMS.shape[2]):
            cv2_SWIMS[:,i,j] = np.mean(dmi_weights) * cv2_dmi[:,i,j] + np.mean(au_weights) * cv2_ausmi[:,i,j] + np.mean(n34_weights) * cv2_n34[:,i,j] + np.mean(sc_weights) * cv2_sc[j,:]

    for i in range(cv2_SWIMS.shape[2]):
        cv2_mean_SWIMS[:,i] = np.mean(cv2_SWIMS[:,:,i],axis = 1)

    #for each ensemble member at each forecast lead time calculate how many
    #exceed the threshold of 4.29 for a pSWIMS
    num_exceeding = np.zeros((8,60))
    for i in range(60):
        for j in range(20):
            for k in range(8):
                if cv2_SWIMS[i,j,k] >= 4.29:
                    num_exceeding[k,i] += 1

    return cv2_dates,cv2_SWIMS,cv2_mean_SWIMS,num_exceeding

def make_figure_7(cv2_dates:np.ndarray,cv2_SWIMS:np.ndarray,cv2_mean_SWIMS:np.ndarray,num_exceeding:np.ndarray,
                  SWIMS_dates:np.ndarray,SWIMS_data:np.ndarray) -> None:
    '''
        Produces figure 7 from the prepared CanSIPSv2 model data.

        Parameters:
            cv2_dates (np.ndarray): The date info for the prepared CanSIPSv2 data
            cv2_SWIMS (np.ndarray): The calculated fSWIMS for each ensemble member
            cv2_mean_SWIMS (np.ndarray): The ensemble mean fSWIMS
            num_exceeding (np.ndarray): How many ensemble members exceed the 4.29 pSWIMS threshold
            SWIMS_dates (np.ndarray): The dates for the hSWIMS data
            SWIMS_data (np.ndarray): The hSWIMS data

        Returns:
            None
    '''

    # set up the figure
    fig,ax = plt.subplots(4,2, figsize = (17,14))

    #set up the settings common for every plot
    for row in ax:
        for item in row:
            item.set_ylim(-10,10)
            item.set_xlim(dt.datetime(2017,1,1),dt.datetime(2023,1,1))
            item.axhline(0,color = 'k',linewidth = 0.5)
            item.axhline(4.29,color = 'k',linestyle = ':',linewidth = 1, label = '$\mu$+1.63$\sigma$ for hSWIMS')
            item.axvline(dt.datetime(2018,1,1),color = 'k',linewidth = 0.5)
            item.axvline(dt.datetime(2019,1,1),color = 'k',linewidth = 0.5)
            item.axvline(dt.datetime(2020,1,1),color = 'k',linewidth = 0.5)
            item.axvline(dt.datetime(2021,1,1),color = 'k',linewidth = 0.5)
            item.axvline(dt.datetime(2022,1,1),color = 'k',linewidth = 0.5)
            item.set_yticks(np.arange(-10,12,2))
            item.set_ylabel('SWIMS Value',fontsize = 13)
            rec1 = patches.Rectangle([mdates.date2num(dt.datetime(2017,8,1)),9],30,1.5,clip_on = False,facecolor = '#00d4a4',alpha = 1,zorder = 10,edgecolor = 'k')
            rec2 = patches.Rectangle([mdates.date2num(dt.datetime(2019,7,25)),9],75,1.5,clip_on = False,facecolor = '#00d4a4',alpha = 1,zorder = 10,edgecolor = 'k')
            item.add_patch(rec1)
            item.add_patch(rec2)
            item.plot(SWIMS_dates,SWIMS_data,color = 'k',linewidth = 3,label = 'hSWIMS')


    # add the ensemble means to each plot
    ax[0,0].plot(cv2_dates[0,:],cv2_mean_SWIMS[:,0],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')
    ax[0,1].plot(cv2_dates[1,:],cv2_mean_SWIMS[:,1],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')
    ax[1,0].plot(cv2_dates[2,:],cv2_mean_SWIMS[:,2],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')
    ax[1,1].plot(cv2_dates[3,:],cv2_mean_SWIMS[:,3],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')
    ax[2,0].plot(cv2_dates[4,:],cv2_mean_SWIMS[:,4],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')
    ax[2,1].plot(cv2_dates[5,:],cv2_mean_SWIMS[:,5],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')
    ax[3,0].plot(cv2_dates[6,:],cv2_mean_SWIMS[:,6],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')
    ax[3,1].plot(cv2_dates[7,:],cv2_mean_SWIMS[:,7],color = 'r',linewidth = 2,linestyle = '-.',zorder = 10,label = 'Ensemble Mean fSWIMS')

    span_col = "#156D05" 
    thr = 5
    for i in range(cv2_SWIMS.shape[0]):
        if num_exceeding[0,i] >= thr:
            ax[0,0].axvspan(cv2_dates[0,i]+dt.timedelta(days = -15),cv2_dates[0,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)
        if num_exceeding[1,i] >= thr:
            ax[0,1].axvspan(cv2_dates[1,i]+dt.timedelta(days = -15),cv2_dates[1,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)
        if num_exceeding[2,i] >= thr:
            ax[1,0].axvspan(cv2_dates[2,i]+dt.timedelta(days = -15),cv2_dates[2,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)
        if num_exceeding[3,i] >= thr:
            ax[1,1].axvspan(cv2_dates[3,i]+dt.timedelta(days = -15),cv2_dates[3,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)
        if num_exceeding[4,i] >= thr:
            ax[2,0].axvspan(cv2_dates[4,i]+dt.timedelta(days = -15),cv2_dates[4,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)
        if num_exceeding[5,i] >= thr:
            ax[2,1].axvspan(cv2_dates[5,i]+dt.timedelta(days = -15),cv2_dates[5,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)
        if num_exceeding[6,i] >= thr:
            ax[3,0].axvspan(cv2_dates[6,i]+dt.timedelta(days = -15),cv2_dates[6,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)
        if num_exceeding[7,i] >= thr:
            ax[3,1].axvspan(cv2_dates[7,i]+dt.timedelta(days = -15),cv2_dates[7,i]+dt.timedelta(days = 15),color = span_col,alpha = 0.4,zorder = 1)

    #add the ensemble spread to the plot
    ecol = "#FA6E6E"
    ax[0,0].fill_between(cv2_dates[0,:],np.min(cv2_SWIMS[:,:,0],axis = 1),np.max(cv2_SWIMS[:,:,0],axis = 1),color = ecol,alpha = 0.5,zorder = 4,label = 'Ensemble Spread for fSWIMS')
    ax[0,1].fill_between(cv2_dates[1,:],np.min(cv2_SWIMS[:,:,1],axis = 1),np.max(cv2_SWIMS[:,:,1],axis = 1),color = ecol,alpha = 0.5,zorder = 4)
    ax[1,0].fill_between(cv2_dates[2,:],np.min(cv2_SWIMS[:,:,2],axis = 1),np.max(cv2_SWIMS[:,:,2],axis = 1),color = ecol,alpha = 0.5,zorder = 4)
    ax[1,1].fill_between(cv2_dates[3,:],np.min(cv2_SWIMS[:,:,3],axis = 1),np.max(cv2_SWIMS[:,:,3],axis = 1),color = ecol,alpha = 0.5,zorder = 4)
    ax[2,0].fill_between(cv2_dates[4,:],np.min(cv2_SWIMS[:,:,4],axis = 1),np.max(cv2_SWIMS[:,:,4],axis = 1),color = ecol,alpha = 0.5,zorder = 4)
    ax[2,1].fill_between(cv2_dates[5,:],np.min(cv2_SWIMS[:,:,5],axis = 1),np.max(cv2_SWIMS[:,:,5],axis = 1),color = ecol,alpha = 0.5,zorder = 4)
    ax[3,0].fill_between(cv2_dates[6,:],np.min(cv2_SWIMS[:,:,6],axis = 1),np.max(cv2_SWIMS[:,:,6],axis = 1),color = ecol,alpha = 0.5,zorder = 4)
    ax[3,1].fill_between(cv2_dates[7,:],np.min(cv2_SWIMS[:,:,7],axis = 1),np.max(cv2_SWIMS[:,:,7],axis = 1),color = ecol,alpha = 0.5,zorder = 4)


    #finalize legend
    ax[0,0].axvspan(dt.datetime(2000,1,1),dt.datetime(2001,1,1),color = span_col,alpha = 0.4,label = 'Top 5 Ensemble Members Exceed\n$\mu$+1.63$\sigma$ for hSWIMS')
    ax[0,0].legend(loc = 'lower left',framealpha = 1,ncols = 2)

    #add labels to each plot
    ax[0,0].text(dt.datetime(2016,12,15),10.5,'A.', fontsize = 14)
    ax[0,1].text(dt.datetime(2016,12,15),10.5,'B.', fontsize = 14)
    ax[1,0].text(dt.datetime(2016,12,15),10.5,'C.', fontsize = 14)
    ax[1,1].text(dt.datetime(2016,12,15),10.5,'D.', fontsize = 14)
    ax[2,0].text(dt.datetime(2016,12,15),10.5,'E.', fontsize = 14)
    ax[2,1].text(dt.datetime(2016,12,15),10.5,'F.', fontsize = 14)
    ax[3,0].text(dt.datetime(2016,12,15),10.5,'G.', fontsize = 14)
    ax[3,1].text(dt.datetime(2016,12,15),10.5,'H.', fontsize = 14)

    L_list = np.arange(3.5,11.5,1)
    #add titles to each plot
    ax[0,0].set_title(f'SST Forecast Lead: {L_list[0]} Months, u850 Forecast Lead: {L_list[0]-2} Months')
    ax[0,1].set_title(f'SST Forecast Lead: {L_list[1]} Months, u850 Forecast Lead: {L_list[1]-2} Months')
    ax[1,0].set_title(f'SST Forecast Lead: {L_list[2]} Months, u850 Forecast Lead: {L_list[2]-2} Months')
    ax[1,1].set_title(f'SST Forecast Lead: {L_list[3]} Months, u850 Forecast Lead: {L_list[3]-2} Months')
    ax[2,0].set_title(f'SST Forecast Lead: {L_list[4]} Months, u850 Forecast Lead: {L_list[4]-2} Months')
    ax[2,1].set_title(f'SST Forecast Lead: {L_list[5]} Months, u850 Forecast Lead: {L_list[5]-2} Months')
    ax[3,0].set_title(f'SST Forecast Lead: {L_list[6]} Months, u850 Forecast Lead: {L_list[6]-2} Months')
    ax[3,1].set_title(f'SST Forecast Lead: {L_list[7]} Months, u850 Forecast Lead: {L_list[7]-2} Months')

    plt.savefig('./FIGURES/FIGURE_7.png',dpi = 500, bbox_inches = 'tight')
    plt.savefig('./FIGURES/FIGURE_7.jpg',dpi = 500, bbox_inches = 'tight')

    #plt.show()
    plt.close()

    return None


if os.path.exists('./FIGURES/FIGURE_7.png') and os.path.exists('./FIGURES/FIGURE_7.jpg'):
    print('FIGURE 7 FOUND!.')
else:
    cv2_dates,cv2_SWIMS,cv2_mean_SWIMS,num_exceeding = prep_data_for_figure_7()
    make_figure_7(cv2_dates,cv2_SWIMS,cv2_mean_SWIMS,num_exceeding,SWIMS_dates,SWIMS_data)