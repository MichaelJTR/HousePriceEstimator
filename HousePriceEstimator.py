import tkinter as tk
from tkinter import OptionMenu, StringVar

import pandas as pd
import numpy as np
import kagglehub
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def main():

    # Initialize tkinter window by its resolution and size
    root = tk.Tk()
    root.resizable(width=False, height=False)
    root.title("Housing Price Affordability Estimator")
    window_width = 1280
    window_height = 720
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x_coordinate = int((screen_width / 2) - (window_width / 2))
    y_coordinate = int((screen_height / 2) - (window_height / 2))
    root.geometry(f"{window_width}x{window_height}+{x_coordinate}+{y_coordinate}")

    # Function used for a button to close program window
    def close_window():
        root.quit()

    # Function used for a button to display a scatterplot of all houses by median income to median house price
    def linearGraph():
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df, x='median_income', y='median_house_value', hue='ocean_proximity', alpha=0.6)
        plt.title('Median Income vs. Median House Value by Ocean Proximity')
        plt.xlabel('Median Income ($)')
        plt.ylabel('Median House Value ($)')
        plt.legend(title='Ocean Proximity')
        plt.show()

    # Function used for a button to display several histograms related to data frame
    def amenitiesHisto():
        df.hist(bins=100, figsize=(15, 10))
        fig_manager = plt.get_current_fig_manager()
        fig_manager.window.state('zoomed')
        plt.show()

    # Function used for a button to display distribution of houses by ocean proximity in pie chart format
    def pieGraph():
        df['ocean_proximity'].value_counts().plot.pie( autopct='%1.1f%%', startangle=90)
        plt.title('Distribution of Houses by Ocean Proximity')
        plt.ylabel('')  # Hide the default 'Value' label on the y-axis
        plt.show()

    # Function used for a button to display population density by location in graph format
    def locationGraph():
        ocean_proximity_means = df.groupby("ocean_proximity")["median_house_value"].mean().reset_index()

        plt.figure(figsize=(10, 6))
        sns.barplot(data=ocean_proximity_means, x='ocean_proximity', y='median_house_value')
        plt.title('Average House Value by Ocean Proximity')
        plt.xlabel('Ocean Proximity')
        plt.ylabel('Average House Value ($)')
        plt.xticks(rotation=45)
        plt.show()

    def regressionLine():
        plt.figure(figsize=(10, 6))
        plt.scatter(y_test, y_pred, alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.title(f'Predicted vs. Actual House Values (Random Forest)')
        plt.xlabel('Actual House Value ($)')
        plt.ylabel('Predicted House Value ($)')
        plt.show()

    def validate_numbers_only(text):
        return text.isdecimal() or text == ""

    def update_results():
        inputs = []
        for entry in entries_array:
            inputs.append(int(entry.get()))
        print("\nCollected Inputs:", inputs)
        print(location_variable.get())
        if location_variable.get() == 'Inland':
            x_Input = np.array([[inputs[0], ocean_proximity_pop_means.iloc[1, 1], inputs[1], inputs[2], True, False, False, False]])
            print(f'\nArray Length: {len(x_Input[0])}')
            print(f'\nVariables Being Inputted: {x_Input}\n')
            house_value = reg.predict(x_Input)
            print(f'\nPredicted House Value: {house_value[0]}')
        elif location_variable.get() == 'Island':
            x_Input = np.array([[inputs[0], ocean_proximity_pop_means.iloc[2, 1], inputs[1], inputs[2], False, True, False, False]])
            print(f'\nArray Length: {len(x_Input[0])}')
            print(f'\nVariables Being Inputted: {x_Input}\n')
            house_value = reg.predict(x_Input)
            print(f'\nPredicted House Value: {house_value[0]}')
        elif location_variable.get() == 'Near Bay':
            x_Input = np.array([[inputs[0], ocean_proximity_pop_means.iloc[3, 1], inputs[1], inputs[2], False, False, True, False]])
            print(f'\nArray Length: {len(x_Input[0])}')
            print(f'\nVariables Being Inputted: {x_Input}\n')
            house_value = reg.predict(x_Input)
            print(f'\nPredicted House Value: {house_value[0]}')
        elif location_variable.get() == 'Near Ocean':
            x_Input = np.array([[inputs[0], ocean_proximity_pop_means.iloc[4, 1], inputs[1], inputs[2], False, False, False, True]])
            print(f'\nArray Length: {len(x_Input[0])}')
            print(f'\nVariables Being Inputted: {x_Input}\n')
            house_value = reg.predict(x_Input)
            print(f'\nPredicted House Value: {house_value[0]}')
        results_text = 'The estimated cost of the house  would be $' + "{:.2f}".format(house_value[0])
        results_label.config(text=results_text)

    # Pathway to retrieve data in Excel format
    path = kagglehub.dataset_download("camnugent/california-housing-prices")
    print("Path to dataset files:", path + "\housing.xlsx")

    df = pd.read_csv(path + "\housing.csv")
    pd.set_option('display.max_columns', None)

    print(df)

    # Converts median income to display in tens of thousands
    #df['median_income'] = df['median_income'].apply(lambda x: x*10000)

    # Convert numerical columns to float64, coercing errors to NaN
    numerical_cols = ['longitude', 'latitude', 'housing_median_age', 'total_rooms',
                      'total_bedrooms', 'population', 'households', 'median_income',
                      'median_house_value']
    for col in numerical_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    print(df.columns.to_list())
    print(df.isnull().sum())
    df.fillna({'total_bedrooms': df['total_bedrooms'].mean()}, inplace=True)
    print(df.isnull().sum())

    df = df.dropna(subset=['median_house_value', 'median_income', 'housing_median_age'])

    # Add derived feature: rooms per household, handling division by zero
    df['rooms_per_household'] = np.where(
        df['households'] != 0,
        df['total_rooms'] / df['households'],
        np.nan
    )

    # Drop rows where rooms_per_household is NaN or inf
    df = df.dropna(subset=['rooms_per_household'])
    df = df[np.isfinite(df['rooms_per_household'])]

    # Verify data types and check for non-numeric values
    print("\nData types after cleaning:\n", df.dtypes)
    print("\nMissing values after cleaning:\n", df.isnull().sum())

    # Check for non-numeric values in numerical columns
    for col in numerical_cols + ['rooms_per_household']:
        non_numeric = df[col][~df[col].apply(lambda x: isinstance(x, (int, float)))]
        if not non_numeric.empty:
            print(f"\nNon-numeric values in {col}:\n", non_numeric)
        else:
            print(f"\nNo non-numeric values in {col}")

    # Check for duplicates
    df.duplicated().sum()

    # Encode categorical variable 'ocean_proximity'
    df_encoded = pd.get_dummies(df, columns=['ocean_proximity'], drop_first=True)

    # Define features (X) and target (y)
    # Remove high-VIF features
    X = df_encoded.drop(['median_house_value', 'longitude', 'latitude',
                         'total_rooms', 'households', 'total_bedrooms'], axis=1)
    y = df_encoded['median_house_value']

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X.values, y, test_size=0.2, random_state=42)

    # Scale numerical features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest Regression Used For Model
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_scaled, y_train)

    y_pred = reg.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print('\nTraining Score: ', reg.score(X_train, y_train))
    print('Testing Score: ', reg.score(X_test, y_test))
    print('RMSE: ', rmse)
    print('R2 Score: ', r2_score(y_test, y_pred))

    graph_frame = tk.Frame(root, width=100, height=100)
    graph_frame.pack(side='top', anchor='nw', padx=10, pady=10)

    interact_frame = tk.Frame(root, width=100, height=100)
    interact_frame.pack(anchor='center', padx=10, pady=10)

    # Array to house all entry widgets to be retrieved once data is inputted
    entries_array = []

    # Frame to Contain Four Sections of House Age, Annual Income, Houserooms, and House Location
    inputs_frame = tk.Frame(interact_frame, width=100, height=50)
    inputs_frame.pack(anchor='center')

    # Section for Home Age Frame Containing Label, Description, and Entry BOx
    hAge_frame = tk.Frame(inputs_frame, width=25, height=25)
    hAge_frame.pack(padx=10, pady=5, side=tk.LEFT)
    hAge_label = tk.Label(hAge_frame, text='Home Age')
    hAge_label.config(font =("Courier", 14))
    hAge_label.pack()
    hAge_desc = tk.Label(hAge_frame, text='Enter Between 100 to 1 Years')
    hAge_desc.config(font=("Courier", 8))
    hAge_desc.pack()
    hAge_validation = root.register(validate_numbers_only)
    hAge_entry = tk.Entry(hAge_frame, validate='key', validatecommand=(hAge_validation, '%P'))
    hAge_entry.pack(padx=10, pady=5)
    entries_array.append(hAge_entry)

    # Section for Annual Income Frame Containing Label, Description, and Entry Box
    aIncome_frame = tk.Frame(inputs_frame, width=25, height=25)
    aIncome_frame.pack(padx=10, pady=5, side=tk.LEFT)
    aIncome_label = tk.Label(aIncome_frame, text='Annual Income')
    aIncome_label.config(font =("Courier", 14))
    aIncome_label.pack()
    aIncome_desc = tk.Label(aIncome_frame, text='Enter Positive Annual Income')
    aIncome_desc.config(font=("Courier", 8))
    aIncome_desc.pack()
    aIncome_validation = root.register(validate_numbers_only)
    aIncome_entry = tk.Entry(aIncome_frame, validate='key', validatecommand=(aIncome_validation, '%P'))
    aIncome_entry.pack(padx=10, pady=5)
    entries_array.append(aIncome_entry)

    # Section for Rooms Inside House Frame Containing Label, Description, and Entry Box
    rooms_frame = tk.Frame(inputs_frame, width=25, height=25)
    rooms_frame.pack(padx=10, pady=5, side=tk.LEFT)
    rooms_label = tk.Label(rooms_frame, text='Rooms')
    rooms_label.config(font =("Courier", 14))
    rooms_label.pack()
    rooms_desc = tk.Label(rooms_frame, text='Enter Amount of Rooms in House')
    rooms_desc.config(font=("Courier", 8))
    rooms_desc.pack()
    rooms_validation = root.register(validate_numbers_only)
    rooms_entry = tk.Entry(rooms_frame, validate='key', validatecommand=(rooms_validation, '%P'))
    rooms_entry.pack(padx=10, pady=5)
    entries_array.append(rooms_entry)

    # Section for House Location Frame Containing Label, Description, and Drop Down Box For Four Options
    location_frame = tk.Frame(inputs_frame, width=25, height=25)
    location_frame.pack(padx=10, pady=5, side=tk.LEFT)
    location_label = tk.Label(location_frame, text='House Location')
    location_label.config(font =("Courier", 14))
    location_label.pack()
    location_desc = tk.Label(location_frame, text='Select Location of House')
    location_desc.config(font=("Courier", 8))
    location_desc.pack()
    location_variable = StringVar(root)
    location_variable.set('Inland')
    location_menu = OptionMenu(location_frame, location_variable, 'Inland', 'Island', 'Near Bay', 'Near Ocean')
    location_menu.pack(padx=10, pady=4, side=tk.LEFT)


    submit_frame = tk.Frame(interact_frame,width=100, height=100)
    submit_frame.pack(pady=(10, 5), anchor='center')

    submit_button = tk.Button(submit_frame, text='Submit', width=10, height=3, command=update_results)
    submit_button.pack(pady=(20, 5))

    results_frame = tk.Frame(submit_frame, width=50, height=50)
    results_frame.pack(padx=5, pady=5)
    results_label = tk.Label(results_frame, text='')
    results_label.config(font=("Courier", 14))
    results_label.pack()

    quit_button = tk.Button(root, text="Quit", width=10, height=3, command=close_window)
    quit_button.pack(side=tk.BOTTOM, pady=(10, 5))


    histo_button = tk.Button(graph_frame, text='Histograms', command=amenitiesHisto)
    histo_button.pack(pady=15)

    linear_button = tk.Button(graph_frame, text='Scatter Plot Location', command=linearGraph)
    linear_button.pack(pady=15)

    pie_button = tk.Button(graph_frame, text='Pie Graph', command=pieGraph)
    pie_button.pack(pady=15)

    location_button = tk.Button(graph_frame, text='Location Graph', command=locationGraph)
    location_button.pack(pady=15)

    regression_button = tk.Button(graph_frame, text='Regression Line Graph', command=regressionLine)
    regression_button.pack(pady=15)


    ocean_proximity_pop_means = df.groupby("ocean_proximity")["population"].mean().reset_index()



    root.mainloop()


if __name__ == '__main__':
    main()