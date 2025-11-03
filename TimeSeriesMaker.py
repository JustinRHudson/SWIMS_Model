'''
    This file makes and then tests the various time series which are part of 
    the SWIMS model testing and fitting process.

    This file assumes you have the milky sea database of Hudson & Miller 2025
    as well as the data necessary to create the AUSMI, DMI, and Niño 3.4
    indices.

    This file takes a long time to run. The data output by this file is
    provided in the TIMESERIES folder within the provided DATA folder alongside
    this code.

    The files output by this are limited to only show weight combinations that
    give 7 or more milky seas in the top 10 time periods. If every weight
    combination and the number was printed the output files would be way too
    large to archive via GitHub and Zenodo.

    If you want to see the full output please modify line 596 to have the 
    expression "num_verified >= 0".
'''

###### IMPORTS GO HERE ######
## STANDARD LIBARIES ##
from multiprocessing import Process
import os
import time
## PUBLIC LIBRARIES ##
import datetime as dt
from netCDF4 import Dataset
import numpy as np
import numpy.ma as ma
import pandas as pd

###### DATA PATHS GO HERE ######
ausmi_file = './DATA/AUSMI_ERA5_850hPa_winds.nc'
db_file = './DATA/Supplemental_2.tsv'
dmi_file = './DATA/CC_CORRECTED_DMI.txt'
n34_file = './DATA/N34_Index.txt'

###### WEIGHTS/PARAMETERS GO HERE ######
weight_step = 0.1
weight_range = 3
au_weights = np.arange(-weight_range,weight_range+weight_step,weight_step)
dmi_weights = np.arange(-weight_range,weight_range+weight_step,weight_step)
n34_weights = np.arange(-weight_range,weight_range+weight_step,weight_step)
sc_weights = np.arange(-weight_range,weight_range+weight_step,weight_step)

###### FUNCTIONS GO HERE ######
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

def standardize_1d(time_series:np.ndarray) -> np.ndarray:
    '''
        Standardize's a 1-dimensional time series by subtracting the mean and
        dividing by the standard deviation

        Parameters:
            time_series (np.ndarray): The time series to be standardized

        Returns:
            std_ts (np.ndarray): The standardized time series
    '''
    #standardize a 1-dimensional time series

    ts_mean = np.nanmean(time_series)
    ts_std = np.nanstd(time_series)

    std_ts = (time_series - ts_mean) / ts_std

    return std_ts

def grab_data_past_date(data_dates:np.ndarray,data:np.ndarray,
                        target_date:dt.datetime,lags:int = 0
                        ) -> tuple[np.ndarray]:
    '''
        Given paired arrays of dates and data, grab all data that occurs past
        a particular date, there is an optional keyword argument to get data
        time-step sized legs relative to the target date

        Parameters:
            data_dates (np.ndarray): The dates for the data
            data (np.ndarray): The array holding the data
            target_date (dt.datetime): The date to grab all data past
            lags (int): How many timestep lags to include for making lagged
                data arrays, default = 0 (no lag)
        
        Returns:
            time_limited_dates (np.ndarray): The dates of the data once the 
                data has been trimmed to only be after the target date
            time_limited_data (np.ndarray): The data trimmed to only occur
                after the target date
    '''
    date_day_difs = np.array([(target_date - dd).days for dd in data_dates])
    date_inds = np.array(np.where(date_day_difs <= 0)[0] - lags,dtype = int) # modifies the indices based on the desired lag
    time_limited_dates = data_dates[date_inds]
    time_limited_data = data[date_inds]

    return time_limited_dates,time_limited_data

def grab_data_before_date(data_dates:np.ndarray,data:np.ndarray,
                          target_date:dt.datetime,lags:int = 0) -> tuple[np.ndarray]:
    '''
        Given paired arrays of dates and data, grab all data that occurs before
        a particular date.

        Parameters:
            data_dates (np.ndarray): The dates for the data
            data (np.ndarray): The array holding the data
            target_date (dt.datetime): The date to grab all data before
            lags (int): How many timesep lags to include for making lagged
                data arrays, default = 0 (no lag)
        
        Returns:
            time_limited_dates (np.ndarray): The dates of the data once the 
                data has been trimmed to only be before the target date
            time_limited_data (np.ndarray): The data trimmed to only occur
                before the target date
    '''

    date_day_difs = np.array([(target_date - dd).days for dd in data_dates])
    date_inds = np.array(np.where(date_day_difs > 0)[0] + lags,dtype = int)
    time_limited_dates = data_dates[date_inds]
    time_limited_data = data[date_inds]

    return time_limited_dates,time_limited_data

def grab_data_upto_date(data_dates:np.ndarray,data:np.ndarray,
                        target_date:dt.datetime) -> tuple[np.ndarray]:
    '''
        Given paired arrays of dates and data, grab all data that occurs before
        and upto a particular date. Is similar to grab_data_before_date but is
        inclusive of the target_date if target_data is in data_dates.

        Parameters:
            data_dates (np.ndarray): The dates for the data
            data (np.ndarray): The array holding the data
            target_date (dt.datetime): The date to grab all data upto
        
        Returns:
            time_limited_dates (np.ndarray): The dates of the data once the 
                data has been trimmed to only be before the target date
            time_limited_data (np.ndarray): The data trimmed to only occur
                before the target date
    '''

    date_day_difs = np.array([(target_date - dd).days for dd in data_dates])
    date_inds = np.array(np.where(date_day_difs >= 0)[0],dtype = int)
    time_limited_dates = data_dates[date_inds]
    time_limited_data = data[date_inds]

    return time_limited_dates,time_limited_data

def convert_datetime_to_numpy(doi:dt.datetime) -> np.datetime64:
    '''
        Converts a datetime date to a numpy datetime64 date

        Parameters:
            doi (dt.datetime): The date of interest (doi)

        Returns:
            np_date (np.datetime64): The converted date
    '''

    np_date = np.datetime64(f'{int(doi.year)}-' + str(doi.month).zfill(2))

    return np_date

def convert_numpy_to_datetime(doi:np.datetime64) -> dt.datetime:
    '''
        Converts a numpy datetime64 date to a datetime date

        Paramters:
            doi (np.datetime64): The date of interest (doi)
        
        Returns:
            dt_date (dt.datetime): The converted date
    '''

    dt_date = dt.datetime.strptime(doi+'-01','%Y-%m-%d')

    return dt_date

def date_group_combiner(date_list:list,group_distance:int) -> list:
    '''
        Combines dates within a single list of dates into groups based on their
        temporal distance from one another

        Parameters:
            date_list (list): The list of dates to combine into groups
            group_distance (int): the temporal distance in months to group
                dates together with
        
        Returns:
            new_date_group_list (list): A list containing the new groups of
                combined dates
    '''
    #first sort the groups within the date list
    sorted_date_list = [sorted(dates) for dates in date_list]
    new_date_group_list = []
    removed_groups = []
    #make the recursion flag
    num_combined_groups = 0
    #now loop over the sorted date list and see which ones should be combined
    for i in range(len(sorted_date_list)):
        final_date = convert_datetime_to_numpy(sorted_date_list[i][-1])
        for j in range(i+1,len(sorted_date_list)):
            initial_date = convert_datetime_to_numpy(sorted_date_list[j][0])
            if np.abs((final_date - initial_date)/np.timedelta64(1,'M')) <= group_distance:
                num_combined_groups += 1
                removed_groups.append(j)
                for k in range(len(sorted_date_list[j])):
                    sorted_date_list[i].append(sorted_date_list[j][k])
    
    for i in range(len(sorted_date_list)):
        if i not in removed_groups:
            new_date_group_list.append(sorted_date_list[i])
    
    if num_combined_groups > 0:
        new_date_group_list = date_group_combiner(new_date_group_list,group_distance)
        return new_date_group_list
    else:
        return new_date_group_list


def group_dates(date_list:np.ndarray,group_distance:int) -> np.ndarray:
    '''
        Given a numpy array of dates groups the objects within them together
        based on how far apart the dates are. If the distance (in months) between
        dates is less than group_distance the dates are grouped together. 

        Parameters:
            date_list (np.ndarray): numpy array containing lists of dates
            group_distance (int): The distance to group the dates together with.

        Returns:
            combined_group_list (list): A list containing all of the combined
                groups of dates
    '''

    #make lists to hold the combined dates
    new_date_list = []
    #records which dates have combined
    dates_that_have_been_combined = []
    #loop over the dates
    for i in range(len(date_list)):
        comparison_date = convert_datetime_to_numpy(date_list[i])
        #if it is the initial date need to make the beginning of the list
        if i == 0:
            #need to compare it against every other date after it
            combined_inds = [i]
            current_date_group = [date_list[i]]
            for j in range(i+1,len(date_list)):
                further_date = convert_datetime_to_numpy(date_list[j])
                #now check the distance between the dates in months
                if np.abs((comparison_date - further_date)/np.timedelta64(1,'M')) <= group_distance:
                    combined_inds.append(j)
                    current_date_group.append(date_list[j])
            for k in range(len(combined_inds)):
                dates_that_have_been_combined.append(combined_inds[k])
            new_date_list.append(current_date_group)
        if i > 0:
            #first need to check this one hasn't already been combined
            if i not in dates_that_have_been_combined:
                #next I need to compare it against the existing date groups
                for j in range(len(new_date_list)):
                    date_group_member = convert_datetime_to_numpy(new_date_list[j][-1])
                    if np.abs((comparison_date - date_group_member)/np.timedelta64(1,'M')) <= group_distance:
                        dates_that_have_been_combined.append(i)
                        new_date_list[j].append(date_list[i])
                        break
            #next make a new set in case it hasn't been combined with another
            if i not in dates_that_have_been_combined:
                combined_inds = [i]
                current_date_group = [date_list[i]]
                for j in range(i+1,len(date_list)):
                    further_date = convert_datetime_to_numpy(date_list[j])
                    #now check the distance between the dates in months
                    if np.abs((comparison_date - further_date)/np.timedelta64(1,'M')) <= group_distance:
                        combined_inds.append(j)
                        current_date_group.append(date_list[j])
                for k in range(len(combined_inds)):
                    dates_that_have_been_combined.append(combined_inds[k])
                new_date_list.append(current_date_group)


    #now loop over the date groups and ensure none of them should be combined
    combined_group_list = date_group_combiner(new_date_list,group_distance)
                
    return np.array(combined_group_list,dtype = object)

def identify_top_N_time_periods(time_series:np.ndarray,time_series_dates:np.ndarray,N:int) -> np.ndarray:
    '''
        Given a time series identifies the time periods of the top N values and returns them.

        Parameters:
            time_series (np.ndarray): The time series to find the top N time 
                periods for
            time_series_dates (np.ndarray): numpy array containing dates/times
                that go with time_series
            N (int): The number of top time periods you want to identify.
    '''

    #sort the time period and dates together
    sorted_pair = sorted(zip(time_series,time_series_dates))

    sorted_dates = [sdf[1] for sdf in sorted_pair]
    sorted_vals = [sdf[0] for sdf in sorted_pair]

    #now take the top N dates and put them in an array
    top_N_dates = np.flip(sorted_dates[-N:])
    #group them
    grouped_dates = group_dates(top_N_dates,3)
    num_iterations = 0
    while len(grouped_dates) < N:
        num_iterations += 1
        new_top_N = np.flip(sorted_dates[-(N+num_iterations):])
        grouped_dates = group_dates(new_top_N,3)
        if num_iterations > 100:
            break
        
    return grouped_dates

def check_if_time_period_has_obs(time_periods:list,ob_dates:list) -> tuple[list,int]:
    '''
        Checks if an identified time period contains an observation of a milky sea

        Parameters:
            time_periods (list): the time periods to check
            ob_dates (list): the dates of the observations

        Return:
            verified (list): A list stating whether each time period was
                verified as containing an observation
            num_verified (list): The total number of time periods verified as
                containing a milky sea observation
    '''

    #loop through the time_periods and check if there is a MS ob within that time period
    verified = ['No Ob']*len(time_periods)
    num_verified = 0
    for i in range(len(time_periods)):
        complete_dates = []
        if time_periods[i][-1].month < 12:
            end_date = dt.datetime(time_periods[i][0].year,time_periods[i][-1].month+1,1)
        else:
            end_date = dt.datetime(time_periods[i][0].year+1,1,1)
        for j in range((end_date-time_periods[i][0]).days):
            complete_dates.append(time_periods[i][0] + dt.timedelta(days = j))
        for obd  in ob_dates:
            if obd in complete_dates:
                verified[i] = ['MS Observed']
                num_verified += 1
                break
    
    return verified,num_verified

def report_top_N_time_periods(time_periods:list,ob_dates:list) -> None:
    '''
        Print out the top N time periods and whether or not they contain a 
        milky sea observation

        Parameters:
            time_periods (list): The time periods identified by the model
            ob_dates (list): The dates of the observation to compare against

        Returns:
            None
    '''
    verified,num_verified = check_if_time_period_has_obs(time_periods,ob_dates)
    for i in range(len(time_periods)):
        print(f'{i+1}.) ' + time_periods[i][0].strftime('%Y-%m') + ' through ' + time_periods[i][-1].strftime('%Y-%m') + ': ' + verified[i][0])
    print(f'Num Verified: {num_verified}/{len(time_periods)}')

    return None

def make_timeseries(ob_dates:list,sc_data:np.ndarray,sc_dates:np.ndarray,
                    dmi_data:np.ndarray,au_data:np.ndarray,n34_data:np.ndarray,
                    filename:str) -> None:
    '''
        Make a file containing the weights for every combination of weights
        that exceeds a particular number of verified time periods with obs

        Parameters:
            ob_dates (list): The dates of the observations
            sc_date (np.ndarray): The standard seasonal cycle time series
            sc_dates (np.ndarray): The dates corresponding to sc_data, dmi_data,
                au_data, and n34_data
            dmi_data (np.ndarray): The standardized DMI time series
            au_data (np.ndarray): The standardized AUSMI time series
            n34_data (np.ndarray): The standardized Niño 3.4 time series
            filename (str): The filename to save the verification data to

        Returns:
            None
    '''
    f = open(filename,'w')
    f.write('DMI_WEIGHT,SC_WEIGHT,AU_WEIGHT,N34_WEIGHT,NUM_VERIFIED\n')
    f.close()
    for i in range(len(dmi_weights)):
        for j in range(len(sc_weights)):
            if filename == '000.txt': 
                print(f'{i}/{len(dmi_weights)} {j}/{len(sc_weights)}')
            for k in range(len(au_weights)):
                for m in range(len(n34_weights)):
                    ts = (dmi_data * dmi_weights[i]) + (sc_data * sc_weights[j]) + (au_data * au_weights[k]) + (n34_data * n34_weights[m])
                    top_N_timeperiods = identify_top_N_time_periods(ts,sc_dates,10)
                    _,num_verified = check_if_time_period_has_obs(top_N_timeperiods,ob_dates)
                    if num_verified >= 7:
                        f = open(filename,'a')
                        f.write(f'{dmi_weights[i]:.1f},{sc_weights[j]:.1f},{au_weights[k]:.1f},{n34_weights[m]:.1f},{int(num_verified)}\n')
                        f.close()

    return None

###### MAIN GOES HERE ######
if __name__ == '__main__':
    print('Loading and Preprocessing Data...')
    ###### DATA IS LOADED HERE ######
    # Ausmi Data #
    au_lons = ma.getdata(Dataset(ausmi_file).variables['longitude'][:])
    au_lats = ma.getdata(Dataset(ausmi_file).variables['latitude'][:])
    au_time = ma.getdata(Dataset(ausmi_file).variables['valid_time'][:])
    au_u850 = ma.getdata(Dataset(ausmi_file).variables['u'][:,0,:,:])
    au_dates = np.array([dt.datetime.fromtimestamp(time) + dt.timedelta(hours=13) for time in au_time])
    au_dates = np.array([dt.datetime(aud.year,aud.month,1) for aud in au_dates])[12:]
    au_index = np.nanmean(au_u850[:],axis = (1,2))[12:]

    # Niño 3.4 Data #
    n34_year,n34_jan,n34_feb,n34_mar,n34_apr,n34_may,n34_jun,n34_jul,n34_aug,n34_sep,n34_oct,n34_nov,n34_dec = np.loadtxt(n34_file,unpack=True)

    # DMI Data #
    dmi_days,dmi_values = np.loadtxt(dmi_file,unpack = True,dtype = str,delimiter=',')
    dmi_dates = np.array([dt.datetime(1870,1,1) + dt.timedelta(days = int(d)) for d in dmi_days])
    dmi_dates = np.array([dt.datetime(dd.year,dd.month,1) for dd in dmi_dates]) #puts dmi dates on the first of each month to match N34
    dmi_values = np.array([float(val) for val in dmi_values])
    dmi_dates = dmi_dates[:-11] # aligns with december 2023
    dmi_values = dmi_values[:-11]
    # Milky Sea Database #
    ms_df = pd.read_csv(db_file,sep = '\t')
    ms_start_dates = ms_df['Observation Start Date'].values
    ms_end_dates = ms_df['Observation End Date'].values
    ms_lons = ms_df['Approximate Lon'].values
    ms_lats = ms_df['Approximate Lat'].values

    # Put the Niño 3.4 Data into usable forms
    n34_monthly_dates,n34_data = convert_separate_monthly_data(n34_year,n34_jan,n34_feb,n34_mar,n34_apr,n34_may,n34_jun,n34_jul,n34_aug,n34_sep,n34_oct,n34_nov,n34_dec)
    n34_monthly_dates = n34_monthly_dates[:-12] # aligns with december 2023
    n34_data = n34_data[:-12]

    # put the milky sea database data into the form I want
    # I want the dates for every MS ob within a box around Java
    # 90-120E, 20-5S
    JAVA_BOX = [90,-20,120,-5] #left, bottom, right, top
    ms_start_dates_conv,_ = convert_dates(ms_start_dates,ms_end_dates)
    ms_lats_conv = np.array([get_loc_in_degrees(msl) for msl in ms_lats])
    ms_lons_conv = np.array([get_loc_in_degrees(msl) for msl in ms_lons])
    java_lats,java_lons,java_dates = box_classify(JAVA_BOX,ms_lats_conv,ms_lons_conv,ms_start_dates_conv)

    #create the seasonal cycle for the milky sea data near Java
    # this uses the numbers taken from Figure 4 of Hudson and Miller 2025
    # From Sailors to Satellites: A Curated Database of Bioluminescent Milky Seas Spanning 1600-Present
    java_seasonal_cycle = np.array([0,0,1,0,0,1,6,26,7,5,1,0],dtype = float)
    java_seasonal_cycle /= np.sum(java_seasonal_cycle)
    java_seasonal_cycle /= np.max(java_seasonal_cycle)


    # make a date array corresponding to the seasonal cycle values just so it lines up with everything better
    java_sc_dates = n34_monthly_dates.copy()
    java_sc_data = []
    for i in range(len(java_sc_dates)):
        java_sc_data.append(java_seasonal_cycle[java_sc_dates[i].month -1])
    java_sc_data = np.array(java_sc_data)

    java_dates_1960s_Present,_ = grab_data_past_date(java_dates,java_dates,dt.datetime(1960,1,1))
    java_sc_model_dates,java_sc_model_data = grab_data_past_date(java_sc_dates,java_sc_data,dt.datetime(1960,1,1))

    n34_std_data = standardize_1d(n34_data)
    n34_model_dates_noLag,n34_model_data_noLag = grab_data_past_date(n34_monthly_dates,n34_std_data,dt.datetime(1960,1,1),lags = 0)
    n34_model_dates_Lag1,n34_model_data_Lag1 = grab_data_past_date(n34_monthly_dates,n34_std_data,dt.datetime(1960,1,1),lags = 1)
    n34_model_dates_Lag2,n34_model_data_Lag2 = grab_data_past_date(n34_monthly_dates,n34_std_data,dt.datetime(1960,1,1),lags = 2)
    n34_model_dates_Lag3,n34_model_data_Lag3 = grab_data_past_date(n34_monthly_dates,n34_std_data,dt.datetime(1960,1,1),lags = 3)
    n34_model_dates_Lag4,n34_model_data_Lag4 = grab_data_past_date(n34_monthly_dates,n34_std_data,dt.datetime(1960,1,1),lags = 4)

    dmi_std_data = standardize_1d(dmi_values)
    dmi_model_dates_noLag,dmi_model_data_noLag = grab_data_past_date(dmi_dates,dmi_std_data,dt.datetime(1960,1,1),lags = 0)
    dmi_model_dates_Lag1,dmi_model_data_Lag1 = grab_data_past_date(dmi_dates,dmi_std_data,dt.datetime(1960,1,1),lags = 1)
    dmi_model_dates_Lag2,dmi_model_data_Lag2 = grab_data_past_date(dmi_dates,dmi_std_data,dt.datetime(1960,1,1),lags = 2)
    dmi_model_dates_Lag3,dmi_model_data_Lag3 = grab_data_past_date(dmi_dates,dmi_std_data,dt.datetime(1960,1,1),lags = 3)
    dmi_model_dates_Lag4,dmi_model_data_Lag4 = grab_data_past_date(dmi_dates,dmi_std_data,dt.datetime(1960,1,1),lags = 4)

    au_std_data = standardize_1d(au_index)
    au_model_dates_noLag,au_model_data_noLag = grab_data_past_date(au_dates,au_std_data,dt.datetime(1960,1,1),lags = 0)
    au_model_dates_Lag1,au_model_data_Lag1 = grab_data_past_date(au_dates,au_std_data,dt.datetime(1960,1,1),lags = 1)
    au_model_dates_Lag2,au_model_data_Lag2 = grab_data_past_date(au_dates,au_std_data,dt.datetime(1960,1,1),lags = 2)
    au_model_dates_Lag3,au_model_data_Lag3 = grab_data_past_date(au_dates,au_std_data,dt.datetime(1960,1,1),lags = 3)
    au_model_dates_Lag4,au_model_data_Lag4 = grab_data_past_date(au_dates,au_std_data,dt.datetime(1960,1,1),lags = 4)

    print('Data Preprocessed! Initiating Multiprocess TS Creation...')
    # Change directory to where I am going to save the data
    os.chdir('./DATA/TIMESERIES/')
    # Define all of the processes here
    
    p000 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_noLag,
                                              n34_model_data_noLag,'000.txt',))
    p001 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_noLag,
                                              n34_model_data_Lag1,'001.txt',))
    p002 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_noLag,
                                              n34_model_data_Lag2,'002.txt',))
    p010 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_Lag1,
                                              n34_model_data_noLag,'010.txt',))
    p011 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_Lag1,
                                              n34_model_data_Lag1,'011.txt',))
    p012 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_Lag1,
                                              n34_model_data_Lag2,'012.txt',))
    p020 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_Lag2,
                                              n34_model_data_noLag,'020.txt',))
    p021 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_Lag2,
                                              n34_model_data_Lag1,'021.txt',))
    p022 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_noLag,au_model_data_Lag2,
                                              n34_model_data_Lag2,'022.txt',))
    p100 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_noLag,
                                              n34_model_data_noLag,'100.txt',))
    p101 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_noLag,
                                              n34_model_data_Lag1,'101.txt',))
    p102 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_noLag,
                                              n34_model_data_Lag2,'102.txt',))
    p110 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_Lag1,
                                              n34_model_data_noLag,'110.txt',))
    p111 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_Lag1,
                                              n34_model_data_Lag1,'111.txt',))
    p112 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_Lag1,
                                              n34_model_data_Lag2,'112.txt',))
    p120 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_Lag2,
                                              n34_model_data_Lag1,'120.txt',))
    p121 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_Lag2,
                                              n34_model_data_Lag1,'121.txt',))
    p122 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag1,au_model_data_Lag2,
                                              n34_model_data_Lag2,'122.txt',))
    p200 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag2,au_model_data_noLag,
                                              n34_model_data_noLag,'200.txt',))
    p201 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag2,au_model_data_noLag,
                                              n34_model_data_Lag1,'201.txt',))
    p202 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag2,au_model_data_noLag,
                                              n34_model_data_Lag2,'202.txt',))
    p210 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag2,au_model_data_Lag1,
                                              n34_model_data_noLag,'210.txt',))
    p211 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag2,au_model_data_Lag1,
                                              n34_model_data_Lag1,'211.txt',))
    p212 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag2,au_model_data_Lag1,
                                              n34_model_data_Lag2,'212.txt',))
    p222 = Process(target=make_timeseries,args=(java_dates_1960s_Present,java_sc_model_data,java_sc_model_dates,
                                              dmi_model_data_Lag2,au_model_data_Lag2,
                                              n34_model_data_Lag2,'222.txt',))
    
    print('Processes Created. Starting Batch 1 of 4...')
    st = time.time()
    p000.start() #1
    p001.start()
    p002.start()
    p010.start()
    p011.start()
    p012.start() #6
    p000.join()
    p001.join()
    p002.join()
    p010.join()
    p011.join()
    p012.join()
    et = time.time()
    tdif = et - st# in seconds
    hrs = tdif // (60 * 60)
    mins = (tdif - (hrs * 60 * 60)) // 60
    secs = tdif - (hrs * 60 * 60) - (mins * 60)
    print(f'ELAPSED TIME: {hrs} Hours, {mins} Minutes, {secs} Seconds')
    print('Batch 1 of 4 Complete! Starting Batch 2 of 4...')
    st = time.time()
    p022.start()
    p100.start()
    p101.start()
    p102.start()
    p110.start()
    p111.start()
    p112.start()
    p022.join()
    p100.join()
    p101.join()
    p102.join()
    p110.join()
    p111.join()
    p112.join()
    et = time.time()
    tdif = et - st# in seconds
    hrs = tdif // (60 * 60)
    mins = (tdif - (hrs * 60 * 60)) // 60
    secs = tdif - (hrs * 60 * 60) - (mins * 60)
    print(f'ELAPSED TIME: {hrs} Hours, {mins} Minutes, {secs} Seconds')
    print('Batch 2 of 4 Complete! Starting Batch 3 of 4...')
    st = time.time()
    p121.start()
    p122.start()
    p200.start()
    p201.start()
    p202.start()
    p210.start()
    p121.join()
    p122.join()
    p200.join()
    p201.join()
    p202.join()
    p210.join()
    et = time.time()
    tdif = et - st# in seconds
    hrs = tdif // (60 * 60)
    mins = (tdif - (hrs * 60 * 60)) // 60
    secs = tdif - (hrs * 60 * 60) - (mins * 60)
    print(f'ELAPSED TIME: {hrs} Hours, {mins} Minutes, {secs} Seconds')
    print('Batch 3 of 4 Complete! Starting Batch 4 of 4...')
    st = time.time()
    p222.start()
    p020.start()
    p021.start()
    p211.start()
    p212.start()
    p120.start()
    p222.join()
    p020.join()
    p021.join()
    p211.join()
    p212.join()
    p120.join()

    et = time.time()
    tdif = et - st# in seconds
    hrs = tdif // (60 * 60)
    mins = (tdif - (hrs * 60 * 60)) // 60
    secs = tdif - (hrs * 60 * 60) - (mins * 60)
    print(f'ELAPSED TIME: {hrs} Hours, {mins} Minutes, {secs} Seconds')
    print('Timeseries Creation Complete!')