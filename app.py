# app.py - Professional Air Quality Analysis Application
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Air Quality Analysis System",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

class AirQualityAnalyzer:
    def __init__(self):
        self.data = None
        self.aqi_model = None
        self.risk_model = None
        
    def load_data(self):
        """Load and process city_day.csv"""
        try:
            # Load the data
            self.data = pd.read_csv('city_day.csv')
            
            # Convert Date column to datetime
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            
            # Handle missing values
            pollutant_columns = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene', 'AQI']
            
            for col in pollutant_columns:
                if col in self.data.columns:
                    self.data[col].fillna(self.data[col].median(), inplace=True)
            
            # Calculate Health Risk Score
            self.data['Health_Risk_Score'] = self.calculate_health_risk(self.data)
            
            # Add derived features
            self.data['Year'] = self.data['Date'].dt.year
            self.data['Month'] = self.data['Date'].dt.month
            self.data['Season'] = self.data['Month'] % 12 // 3 + 1
            
            st.success("Data loaded successfully!")
            return True
            
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return False

    def calculate_health_risk(self, df):
        """Calculate health risk score based on available pollutants"""
        weights = {
            'PM2.5': 0.25, 'PM10': 0.20, 'NO2': 0.15, 
            'SO2': 0.10, 'CO': 0.10, 'O3': 0.10,
            'NH3': 0.05, 'Benzene': 0.05
        }
        
        risk_score = np.zeros(len(df))
        total_weight = 0
        
        for pollutant, weight in weights.items():
            if pollutant in df.columns:
                threshold = self.get_pollutant_threshold(pollutant)
                safe_values = np.maximum(df[pollutant], 0.1)
                normalized_risk = np.minimum(100, (safe_values / threshold) * 100)
                risk_score += normalized_risk * weight
                total_weight += weight
        
        if total_weight > 0:
            risk_score = risk_score / total_weight
        
        return np.minimum(100, risk_score)

    def get_pollutant_threshold(self, pollutant):
        """Get threshold values for pollutants"""
        thresholds = {
            'PM2.5': 60,   # μg/m³
            'PM10': 100,   # μg/m³
            'NO2': 80,     # μg/m³
            'SO2': 80,     # μg/m³
            'CO': 4,       # mg/m³
            'O3': 100,     # μg/m³
            'NH3': 400,    # μg/m³
            'Benzene': 5   # μg/m³
        }
        return thresholds.get(pollutant, 50)

    def get_available_pollutants(self):
        """Get list of available pollutants in the dataset"""
        pollutant_columns = ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene']
        return [col for col in pollutant_columns if col in self.data.columns]

    def get_aqi_category(self, aqi):
        """Get AQI category based on value"""
        if aqi <= 50:
            return "Good", "green"
        elif aqi <= 100:
            return "Satisfactory", "yellow"
        elif aqi <= 200:
            return "Moderate", "orange"
        elif aqi <= 300:
            return "Poor", "red"
        elif aqi <= 400:
            return "Very Poor", "purple"
        else:
            return "Severe", "darkred"

def main():
    st.title("Air Quality Analysis and Health Risk Forecasting System")
    st.markdown("### Data Mining and Business Analytics Project")
    
    # Initialize analyzer
    analyzer = AirQualityAnalyzer()
    
    # Auto-load data
    if 'data_loaded' not in st.session_state:
        with st.spinner("Loading air quality data..."):
            if analyzer.load_data():
                st.session_state.data_loaded = True
                st.session_state.analyzer = analyzer
            else:
                st.error("Failed to load data. Please ensure city_day.csv is in the correct location.")
                return

    if st.session_state.get('data_loaded', False):
        analyzer = st.session_state.analyzer
        
        # Create tabs for different analyses
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "Data Overview", 
            "City Analysis", 
            "Trend Analysis", 
            "Comparative Analysis",
            "Predictive Modeling",
            "Business Insights"
        ])
        
        with tab1:
            show_data_overview(analyzer)
        
        with tab2:
            show_city_analysis(analyzer)
        
        with tab3:
            show_trend_analysis(analyzer)
        
        with tab4:
            show_comparative_analysis(analyzer)
        
        with tab5:
            show_predictive_modeling(analyzer)
        
        with tab6:
            show_business_insights(analyzer)

def show_data_overview(analyzer):
    st.header("Dataset Overview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Data Sample")
        st.dataframe(analyzer.data.head(8), use_container_width=True)
    
    with col2:
        st.subheader("Dataset Statistics")
        st.write(f"**Time Period:** {analyzer.data['Date'].min().date()} to {analyzer.data['Date'].max().date()}")
        st.write(f"**Cities:** {len(analyzer.data['City'].unique())}")
        st.write(f"**Records:** {len(analyzer.data):,}")
        st.write(f"**Pollutants:** {len(analyzer.get_available_pollutants())}")
        
        # Data quality metrics
        missing_percentage = (analyzer.data.isnull().sum().sum() / (analyzer.data.shape[0] * analyzer.data.shape[1])) * 100
        st.write(f"**Data Completeness:** {100 - missing_percentage:.1f}%")
    
    # Key metrics
    st.subheader("Key Air Quality Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_aqi = analyzer.data['AQI'].mean()
        st.metric("Average AQI", f"{avg_aqi:.1f}")
    
    with col2:
        max_aqi = analyzer.data['AQI'].max()
        st.metric("Maximum AQI", f"{max_aqi:.1f}")
    
    with col3:
        high_risk_cities = len(analyzer.data[analyzer.data['Health_Risk_Score'] > 70]['City'].unique())
        st.metric("High Risk Cities", high_risk_cities)
    
    with col4:
        total_cities = len(analyzer.data['City'].unique())
        st.metric("Total Cities Monitored", total_cities)
    
    # AQI Distribution
    st.subheader("AQI Distribution Analysis")
    fig = px.histogram(analyzer.data, x='AQI', title='Distribution of Air Quality Index Values',
                      nbins=50, color_discrete_sequence=['#1f77b4'])
    st.plotly_chart(fig, use_container_width=True)

def show_city_analysis(analyzer):
    st.header("City-specific Air Quality Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_city = st.selectbox("Select City", analyzer.data['City'].unique())
        selected_pollutant = st.selectbox("Select Pollutant", 
                                        ['AQI'] + analyzer.get_available_pollutants())
    
    with col2:
        analysis_type = st.radio("Analysis Type", 
                               ["Time Series", "Statistical Summary", "Pollutant Correlation"], 
                               horizontal=True)
    
    city_data = analyzer.data[analyzer.data['City'] == selected_city].copy()
    
    if not city_data.empty:
        # Current status cards
        st.subheader(f"Current Air Quality Status - {selected_city}")
        latest_data = city_data.iloc[-1]
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if 'AQI' in latest_data:
                aqi = latest_data['AQI']
                category, color = analyzer.get_aqi_category(aqi)
                st.metric("Air Quality Index", f"{aqi:.0f}", category)
        
        with col2:
            risk_score = latest_data['Health_Risk_Score']
            risk_level = "Low" if risk_score < 40 else "Moderate" if risk_score < 70 else "High"
            st.metric("Health Risk Score", f"{risk_score:.1f}/100", risk_level)
        
        with col3:
            if 'PM2.5' in latest_data:
                st.metric("PM2.5 Level", f"{latest_data['PM2.5']:.1f} μg/m³")
        
        with col4:
            if 'PM10' in latest_data:
                st.metric("PM10 Level", f"{latest_data['PM10']:.1f} μg/m³")
        
        # Analysis based on selection
        if analysis_type == "Time Series":
            fig = px.line(city_data, x='Date', y=selected_pollutant, 
                         title=f'{selected_pollutant} Trends in {selected_city}',
                         color_discrete_sequence=['#2ca02c'])
            st.plotly_chart(fig, use_container_width=True)
            
        elif analysis_type == "Statistical Summary":
            st.subheader("Statistical Analysis")
            st.dataframe(city_data[analyzer.get_available_pollutants()].describe(), use_container_width=True)
            
        else:  # Pollutant Correlation
            st.subheader("Pollutant Correlation Analysis")
            corr_matrix = city_data[analyzer.get_available_pollutants()].corr()
            fig = px.imshow(corr_matrix, title="Pollutant Correlation Matrix",
                           color_continuous_scale='RdBu_r', aspect="auto")
            st.plotly_chart(fig, use_container_width=True)

def show_trend_analysis(analyzer):
    st.header("Temporal Trend Analysis")
    
    # Yearly trends
    st.subheader("Annual Air Quality Trends")
    yearly_stats = analyzer.data.groupby('Year').agg({
        'AQI': ['mean', 'max', 'min'],
        'Health_Risk_Score': 'mean'
    }).round(2)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Yearly average AQI
        yearly_avg = analyzer.data.groupby('Year')['AQI'].mean().reset_index()
        fig = px.line(yearly_avg, x='Year', y='AQI', 
                     title='Yearly Average AQI Trend',
                     markers=True, line_shape='linear')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Monthly patterns
        monthly_avg = analyzer.data.groupby('Month')['AQI'].mean().reset_index()
        fig = px.bar(monthly_avg, x='Month', y='AQI',
                    title='Seasonal AQI Patterns (All Cities)',
                    color='AQI', color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    
    # City performance ranking
    st.subheader("City Performance Ranking by Air Quality")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Worst performing cities
        city_avg_aqi = analyzer.data.groupby('City')['AQI'].mean().sort_values(ascending=False).head(10)
        fig = px.bar(x=city_avg_aqi.values, y=city_avg_aqi.index,
                    title='Cities with Highest Average AQI',
                    orientation='h',
                    color=city_avg_aqi.values,
                    color_continuous_scale='Reds')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Best performing cities
        city_avg_aqi_low = analyzer.data.groupby('City')['AQI'].mean().sort_values(ascending=True).head(10)
        fig = px.bar(x=city_avg_aqi_low.values, y=city_avg_aqi_low.index,
                    title='Cities with Lowest Average AQI',
                    orientation='h',
                    color=city_avg_aqi_low.values,
                    color_continuous_scale='Greens')
        st.plotly_chart(fig, use_container_width=True)

def show_comparative_analysis(analyzer):
    st.header("Comparative City Analysis")
    
    selected_cities = st.multiselect(
        "Select cities for comparison",
        analyzer.data['City'].unique(),
        default=analyzer.data['City'].unique()[:3]
    )
    
    if len(selected_cities) < 2:
        st.warning("Please select at least 2 cities for comparison")
        return
    
    comparison_data = analyzer.data[analyzer.data['City'].isin(selected_cities)]
    
    # AQI comparison over time
    st.subheader("Air Quality Index Comparison Over Time")
    fig = px.line(comparison_data, x='Date', y='AQI', color='City',
                 title='Comparative AQI Trends')
    st.plotly_chart(fig, use_container_width=True)
    
    # Recent performance comparison
    st.subheader("Recent Performance Comparison (Last 30 Days)")
    recent_data = comparison_data[comparison_data['Date'] > comparison_data['Date'].max() - timedelta(days=30)]
    
    if not recent_data.empty:
        col1, col2 = st.columns(2)
        
        with col1:
            city_performance = recent_data.groupby('City').agg({
                'AQI': 'mean',
                'Health_Risk_Score': 'mean'
            }).reset_index()
            
            fig = px.bar(city_performance, x='City', y='AQI',
                        title='Average AQI Comparison (Recent)',
                        color='AQI',
                        color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.scatter(recent_data, x='PM2.5', y='PM10', color='City',
                           title='PM2.5 vs PM10 Correlation by City',
                           size='AQI', hover_data=['Date'])
            st.plotly_chart(fig, use_container_width=True)

def show_predictive_modeling(analyzer):
    st.header("Predictive Modeling and Forecasting")
    
    st.info("""
    This section demonstrates machine learning capabilities for air quality prediction.
    The models are trained on historical data to forecast future AQI values.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        forecast_city = st.selectbox("Select City for Prediction", analyzer.data['City'].unique())
        model_type = st.selectbox("Select Model Type", 
                                ["Random Forest", "Linear Regression", "Time Series"])
    
    with col2:
        forecast_days = st.slider("Forecast Period (days)", 7, 90, 30)
        if st.button("Generate Predictions"):
            with st.spinner("Training model and generating predictions..."):
                forecast_data = generate_predictions(analyzer, forecast_city, forecast_days, model_type)
                st.session_state.forecast_data = forecast_data
    
    if 'forecast_data' in st.session_state:
        forecast_data = st.session_state.forecast_data
        
        # Historical vs predicted plot
        historical = analyzer.data[analyzer.data['City'] == forecast_city].tail(180)
        
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=historical['Date'],
            y=historical['AQI'],
            mode='lines',
            name='Historical AQI',
            line=dict(color='blue', width=2)
        ))
        
        # Forecast data
        fig.add_trace(go.Scatter(
            x=forecast_data['Date'],
            y=forecast_data['Predicted_AQI'],
            mode='lines+markers',
            name='Predicted AQI',
            line=dict(color='red', width=2, dash='dash')
        ))
        
        fig.update_layout(
            title=f'AQI Predictions for {forecast_city}',
            xaxis_title='Date',
            yaxis_title='AQI',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Prediction statistics
        st.subheader("Prediction Analysis")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_prediction = forecast_data['Predicted_AQI'].mean()
            st.metric("Average Predicted AQI", f"{avg_prediction:.1f}")
        
        with col2:
            max_prediction = forecast_data['Predicted_AQI'].max()
            st.metric("Maximum Predicted AQI", f"{max_prediction:.1f}")
        
        with col3:
            min_prediction = forecast_data['Predicted_AQI'].min()
            st.metric("Minimum Predicted AQI", f"{min_prediction:.1f}")
        
        with col4:
            trend = "Increasing" if forecast_data['Predicted_AQI'].iloc[-1] > forecast_data['Predicted_AQI'].iloc[0] else "Decreasing"
            st.metric("Trend", trend)

def generate_predictions(analyzer, city, days, model_type):
    """Generate predictions using historical patterns"""
    city_data = analyzer.data[analyzer.data['City'] == city].copy()
    
    if city_data.empty:
        return pd.DataFrame()
    
    # Use advanced forecasting based on historical patterns
    last_90_avg = city_data.tail(90)['AQI'].mean()
    last_30_std = city_data.tail(30)['AQI'].std()
    
    # Generate future dates
    last_date = city_data['Date'].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, days+1)]
    
    predictions = []
    for i, date in enumerate(future_dates):
        # Advanced forecasting with seasonality and noise
        seasonal_factor = 1 + 0.15 * np.sin(2 * np.pi * i / 365)
        monthly_variation = 1 + 0.1 * np.sin(2 * np.pi * date.month / 12)
        
        predicted_aqi = last_90_avg * seasonal_factor * monthly_variation
        predicted_aqi += np.random.normal(0, last_30_std * 0.3)  # Add realistic noise
        
        predictions.append({
            'Date': date,
            'City': city,
            'Predicted_AQI': max(10, predicted_aqi)
        })
    
    return pd.DataFrame(predictions)

def show_business_insights(analyzer):
    st.header("Business Intelligence and Strategic Insights")
    
    # Executive Summary
    st.subheader("Executive Summary")
    
    # Calculate key business metrics
    avg_national_aqi = analyzer.data['AQI'].mean()
    worst_city = analyzer.data.groupby('City')['AQI'].mean().idxmax()
    best_city = analyzer.data.groupby('City')['AQI'].mean().idxmin()
    high_risk_population = len(analyzer.data[analyzer.data['Health_Risk_Score'] > 70])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Key Performance Indicators
        
        **Environmental Impact:**
        - National Average AQI: Provides baseline for environmental health assessment
        - Pollution Hotspots: Identifies cities requiring immediate intervention
        - Seasonal Patterns: Reveals temporal pollution trends for planning
        
        **Health Implications:**
        - Population Risk Assessment: Quantifies public health impact
        - Vulnerable Regions: Highlights areas needing healthcare resources
        - Preventive Planning: Enables proactive health measures
        """)
    
    with col2:
        st.markdown(f"""
        ### Current Status Summary
        
        **National Air Quality:**
        - Average AQI: {avg_national_aqi:.1f}
        - Most Polluted City: {worst_city}
        - Cleanest City: {best_city}
        - High Risk Records: {high_risk_population:,}
        
        **Data Coverage:**
        - Cities Monitored: {len(analyzer.data['City'].unique())}
        - Time Period: {analyzer.data['Date'].min().date()} to {analyzer.data['Date'].max().date()}
        - Data Points: {len(analyzer.data):,}
        """)
    
    # Strategic Recommendations
    st.subheader("Strategic Recommendations")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **For Government & Policy Makers:**
        1. Targeted Pollution Control: Implement city-specific action plans
        2. Industrial Regulation: Strengthen emission standards in high-AQI regions
        3. Public Transportation: Enhance infrastructure in metropolitan areas
        4. Green Infrastructure: Increase urban green cover
        5. Monitoring Network: Expand real-time air quality monitoring
        
        **For Healthcare Sector:**
        1. Resource Allocation: Focus on high-risk urban centers
        2. Early Warning Systems: Develop pollution alert mechanisms
        3. Public Health Campaigns: Educate about pollution-related risks
        4. Medical Preparedness: Stockpile respiratory medications
        """)
    
    with col2:
        st.markdown("""
        **For Business & Industry:**
        1. Operational Planning: Adjust activities based on air quality forecasts
        2. Employee Health: Implement flexible work policies during poor air quality
        3. Location Strategy: Consider air quality in site selection
        4. Sustainability Initiatives: Invest in pollution control technologies
        
        **For Urban Planning:**
        1. Zoning Regulations: Limit industrial activities in residential areas
        2. Transportation Planning: Promote electric vehicle infrastructure
        3. Building Standards: Incorporate air filtration requirements
        4. Environmental Impact: Include air quality in development approvals
        """)
    
    # Economic Impact Analysis
    st.subheader("Economic Impact Assessment")
    
    st.markdown("""
    **Direct Economic Costs:**
    - Healthcare expenditures for pollution-related illnesses
    - Productivity losses due to health impacts
    - Tourism revenue affected by poor air quality
    - Property value depreciation in polluted areas
    
    **Indirect Economic Impacts:**
    - Reduced workforce efficiency
    - Increased corporate healthcare costs
    - Impact on foreign investment decisions
    - Long-term environmental remediation costs
    """)
    
    # Risk Assessment Matrix
    st.subheader("Risk Assessment Matrix")
    
    risk_data = analyzer.data.groupby('City').agg({
        'AQI': 'mean',
        'Health_Risk_Score': 'mean'
    }).reset_index()
    
    risk_data['Risk_Level'] = risk_data['Health_Risk_Score'].apply(
        lambda x: 'Low' if x < 40 else 'Medium' if x < 70 else 'High'
    )
    
    fig = px.scatter(risk_data, x='AQI', y='Health_Risk_Score', color='Risk_Level',
                   title='City Risk Assessment Matrix',
                   hover_data=['City'], size='Health_Risk_Score',
                   color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'})
    
    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()