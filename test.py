# 202283290210æ±ä½³ä¿?
# è¯¾è®¾ï¼å°é£è·¯å¾ä¸å¼ºåº¦é¢æµ
# æ°æ®æ¥æºï¼https://tcdata.typhoon.org.cn/zjljsjj.html
# https://agora.ex.nii.ac.jp/

from urllib.parse import urljoin
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.animation import FuncAnimation
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import os
import sys
import warnings
import re
import glob

# ×Ô¶¯Ñ¡Ôñ¿ÉÓÃµÄÖÐÎÄ×ÖÌåÒÔ±ÜÃâÂÒÂë
from matplotlib import font_manager

def _set_chinese_font(preferred=('Microsoft YaHei', 'SimHei', 'SimSun', 'Noto Sans CJK SC')):
    available = {f.name: f.fname for f in font_manager.fontManager.ttflist}
    for name in preferred:
        if name in available:
            plt.rcParams['font.sans-serif'] = [name]
            return

    # ³¢ÊÔ°´¹Ø¼ü×ÖÆ¥ÅäÈÎÒâ¿ÉÓÃµÄÖÐÎÄ×ÖÌå
    for f in font_manager.fontManager.ttflist:
        n = f.name.lower()
        if 'noto' in n or 'cjk' in n or 'sim' in n or 'hei' in n or 'yahei' in n or 'simsun' in n:
            plt.rcParams['font.sans-serif'] = [f.name]
            return

    # »ØÍËµ½ matplotlib Ä¬ÈÏ×ÖÌå£¨¿ÉÄÜÎÞ·¨ÕýÈ·ÏÔÊ¾ÖÐÎÄ£©
    plt.rcParams['font.sans-serif'] = plt.rcParams.get('font.sans-serif', [])

# ½ûÓÃ¸ººÅ±»Ìæ»»Îª·½¿éµÄÎÊÌâ
plt.rcParams['axes.unicode_minus'] = False

# Á¢¼´ÉèÖÃ£¨Ä£¿éµ¼ÈëÊ±ÉúÐ§£©
_set_chinese_font()

# å¿½ç¥ç¹å®è­¦å
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")


class TyphoonDataLoader:
    """ä»æ¬å°æä»¶å è½½å°é£æ°æ®çç±?"""

    @staticmethod
    def parse_typhoon_data(file_path):
        """è§£æå°é£æ°æ®æä»¶"""
        typhoons = []
        current_typhoon = None
        typhoon_data = []

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                if line.startswith('66666'):
                    # ä¿å­åä¸ä¸ªå°é£çæ°æ®
                    if current_typhoon and typhoon_data:
                        current_typhoon['data'] = pd.DataFrame(typhoon_data)
                        typhoons.append(current_typhoon)

                    # è§£ææ°å°é£å¤´ä¿¡æ¯
                    parts = line.split()
                    if len(parts) < 9:
                        continue

                    typhoon_id = parts[1]
                    name = parts[7] if len(parts) == 9 else ' '.join(parts[7:-1])

                    current_typhoon = {
                        'id': typhoon_id,
                        'name': name,
                        'year': int(parts[0][2:6]),
                        'data_points': int(parts[2]),
                        'create_date': parts[-1]
                    }
                    typhoon_data = []
                else:
                    # è§£ææ°æ®è¡?
                    parts = line.split()
                    if len(parts) < 6:
                        continue

                    timestamp = datetime.strptime(parts[0], '%Y%m%d%H')
                    intensity = int(parts[1])
                    lat = float(parts[2]) / 10  # è½¬æ¢ä¸ºåº¦
                    lon = float(parts[3]) / 10  # è½¬æ¢ä¸ºåº¦
                    pressure = int(parts[4])
                    wind_speed = int(parts[5])  # knots

                    # å°é£éè½¬æ¢ä¸ºkm/h (1 knot = 1.852 km/h)
                    wind_speed_kmh = wind_speed * 1.852

                    typhoon_data.append({
                        'timestamp': timestamp,
                        'intensity': intensity,
                        'latitude': lat,
                        'longitude': lon,
                        'pressure': pressure,
                        'wind_speed': wind_speed_kmh
                    })

        # æ·»å æåä¸ä¸ªå°é£?
        if current_typhoon and typhoon_data:
            current_typhoon['data'] = pd.DataFrame(typhoon_data)
            typhoons.append(current_typhoon)

        return typhoons

    @staticmethod
    def load_year_data(year, data_dir="D:/Typhoon/CMABSTdata"):
        """å è½½æå®å¹´ä»½çå°é£æ°æ?"""
        file_pattern = os.path.join(data_dir, f"CH{year}BST.txt")
        file_paths = glob.glob(file_pattern)

        if not file_paths:
            raise FileNotFoundError(f"æ¾ä¸å°{year}å¹´çå°é£æ°æ®æä»¶")

        all_typhoons = []
        for file_path in file_paths:
            typhoons = TyphoonDataLoader.parse_typhoon_data(file_path)
            for typhoon in typhoons:
                # ä¸ºæ¯ä¸ªå°é£æ°æ®æ·»å IDå?
                typhoon['data']['typhoon_id'] = typhoon['id']
                all_typhoons.append(typhoon['data'])

        if not all_typhoons:
            return pd.DataFrame()

        return pd.concat(all_typhoons, ignore_index=True)


class TyphoonSystem:
    def __init__(self):
        self.data = pd.DataFrame()
        self.models = {}
        self.current_typhoon = None
        self.predicted_path = None
        self.data_loaded = False
        self.data_processed = False
        self.models_trained = False
        self.features = []  # å­å¨ç¹å¾åç§°
        self.typhoon_list = []  # å­å¨å°é£åè¡¨
        self.data_dir = "D:/Typhoon/CMABSTdata"  # é»è®¤æ°æ®ç®å½

    def set_data_dir(self, data_dir):
        """è®¾ç½®æ°æ®ç®å½"""
        self.data_dir = data_dir

    def fetch_typhoon_data(self, year=None):
        """ä»æ¬å°å è½½å°é£åå²æ°æ?"""
        if self.data_loaded:
            print("æ°æ®å·²å è½½ï¼è·³è¿éå¤å è½½")
            return self.data

        print(f"å¼å§å è½½{year}å¹´çå°é£åå²æ°æ®...")

        try:
            self.data = TyphoonDataLoader.load_year_data(year, self.data_dir)

            if self.data.empty:
                raise ValueError(f"æªæ¾å°{year}å¹´çå°é£æ°æ®")

            print(f"æåå è½½{len(self.data)}æ¡å°é£è®°å½?")
            self.data_loaded = True

            # æåå°é£åè¡¨
            self.typhoon_list = self.data['typhoon_id'].unique().tolist()
            return self.data
        except Exception as e:
            print(f"å è½½æ°æ®å¤±è´¥: {str(e)}")
            messagebox.showerror("éè¯¯", f"å è½½æ°æ®å¤±è´¥: {str(e)}")
            return pd.DataFrame()

    def preprocess_data(self):
        """æ°æ®é¢å¤ç?"""
        if not self.data_loaded:
            self.fetch_typhoon_data()

        if self.data_processed:
            print("æ°æ®å·²é¢å¤çï¼è·³è¿éå¤å¤ç?")
            return self.data

        print("å¼å§æ°æ®é¢å¤ç...")

        # æ·»å æ¶é´ç¹å¾
        self.data['hour'] = self.data['timestamp'].dt.hour
        self.data['day_of_year'] = self.data['timestamp'].dt.dayofyear

        # æ·»å ç§»å¨ç¹å¾
        self.data.sort_values(['typhoon_id', 'timestamp'], inplace=True)
        self.data['lat_diff'] = self.data.groupby('typhoon_id')['latitude'].diff()
        self.data['lon_diff'] = self.data.groupby('typhoon_id')['longitude'].diff()
        self.data['speed_diff'] = self.data.groupby('typhoon_id')['wind_speed'].diff()

        # å¡«åç¬¬ä¸ä¸ªç¹çå·®å?
        self.data.fillna(0, inplace=True)

        # æ·»å æ»åç¹å¾
        for lag in [1, 2, 3]:
            self.data[f'lat_lag_{lag}'] = self.data.groupby('typhoon_id')['latitude'].shift(lag)
            self.data[f'lon_lag_{lag}'] = self.data.groupby('typhoon_id')['longitude'].shift(lag)
            self.data[f'wind_lag_{lag}'] = self.data.groupby('typhoon_id')['wind_speed'].shift(lag)

        self.data.dropna(inplace=True)
        print("æ°æ®é¢å¤çå®æ?")
        self.data_processed = True
        return self.data

    def train_models(self):
        """è®­ç»é¢æµæ¨¡å"""
        if not self.data_processed:
            self.preprocess_data()

        if self.models_trained:
            print("æ¨¡åå·²è®­ç»ï¼è·³è¿éå¤è®­ç»")
            return self.models

        print("å¼å§è®­ç»é¢æµæ¨¡å?...")

        # ç¹å¾åæ ç­?
        features = ['latitude', 'longitude', 'wind_speed', 'hour', 'day_of_year',
                    'lat_diff', 'lon_diff', 'speed_diff',
                    'lat_lag_1', 'lon_lag_1', 'wind_lag_1',
                    'lat_lag_2', 'lon_lag_2', 'wind_lag_2']

        self.features = features  # ä¿å­ç¹å¾åç§°

        # è·¯å¾é¢æµæ¨¡å
        X = self.data[features]
        y_lat = self.data['latitude'] + self.data['lat_diff']  # é¢æµä¸ä¸ä¸ªç¹ççº¬åº?
        y_lon = self.data['longitude'] + self.data['lon_diff']  # é¢æµä¸ä¸ä¸ªç¹çç»åº?

        # ååè®­ç»éåæµè¯é?
        X_train, X_test, y_lat_train, y_lat_test, y_lon_train, y_lon_test = train_test_split(
            X, y_lat, y_lon, test_size=0.2, random_state=42 #å?80%ä½ä¸ºè®­ç»é?
        )

        # ä½¿ç¨è®­ç»éç¹å¾?(X_train)åç®æ å?(y_train)è®­ç»éæºæ£®ææ¨¡å
        # è®­ç»çº¬åº¦æ¨¡å
        lat_model = RandomForestRegressor(n_estimators=100, random_state=42)
        lat_model.fit(X_train, y_lat_train)
        lat_pred = lat_model.predict(X_test)
        lat_rmse = np.sqrt(mean_squared_error(y_lat_test, lat_pred))
        print(f"çº¬åº¦é¢æµæ¨¡åRMSE: {lat_rmse:.4f}")

        # è®­ç»ç»åº¦æ¨¡å
        lon_model = RandomForestRegressor(n_estimators=100, random_state=42)
        lon_model.fit(X_train, y_lon_train)
        lon_pred = lon_model.predict(X_test)
        lon_rmse = np.sqrt(mean_squared_error(y_lon_test, lon_pred))
        print(f"ç»åº¦é¢æµæ¨¡åRMSE: {lon_rmse:.4f}")

        # è®­ç»é£éæ¨¡å?
        y_wind = self.data['wind_speed'] + self.data['speed_diff']
        X_train_wind, X_test_wind, y_wind_train, y_wind_test = train_test_split(
            X, y_wind, test_size=0.2, random_state=42
        )
        wind_model = RandomForestRegressor(n_estimators=100, random_state=42)
        wind_model.fit(X_train_wind, y_wind_train)
        wind_pred = wind_model.predict(X_test_wind)
        wind_rmse = np.sqrt(mean_squared_error(y_wind_test, wind_pred))
        print(f"é£éé¢æµæ¨¡åRMSE: {wind_rmse:.4f}")

        self.models = {
            'latitude': lat_model,
            'longitude': lon_model,
            'wind_speed': wind_model
        }

        print("æ¨¡åè®­ç»å®æ")
        self.models_trained = True
        return self.models
    def predict_typhoon_path(self, typhoon_data, steps=12):
        """é¢æµå°é£æªæ¥è·¯å¾"""
        if not self.models_trained:
            self.train_models()

        print("å¼å§å°é£è·¯å¾é¢æµ?...")

        # å¤å¶è¾å¥æ°æ®ä½ä¸ºé¢æµèµ·ç¹
        current_data = typhoon_data.copy()

        # å­å¨é¢æµç»æ
        predictions = []

        for step in range(steps):
            # åå¤ç¹å¾
            features = self.features

            # è·åææ°æ°æ®ç¹
            latest = current_data.iloc[-1].copy()

            # åå»ºç¹å¾åé (ä½¿ç¨DataFrameä¿æç¹å¾åç§°)
            feature_vector = pd.DataFrame([latest[features]], columns=features)

            # é¢æµä¸ä¸ä¸ªä½ç½?
            next_lat = self.models['latitude'].predict(feature_vector)[0]
            next_lon = self.models['longitude'].predict(feature_vector)[0]
            next_wind = self.models['wind_speed'].predict(feature_vector)[0]

            # è®¡ç®å·®å?
            lat_diff = next_lat - latest['latitude']
            lon_diff = next_lon - latest['longitude']
            wind_diff = next_wind - latest['wind_speed']

            # åå»ºæ°æ°æ®ç¹
            next_timestamp = latest['timestamp'] + timedelta(hours=6)
            next_point = {
                'typhoon_id': latest['typhoon_id'],
                'timestamp': next_timestamp,
                'latitude': next_lat,
                'longitude': next_lon,
                'wind_speed': next_wind,
                'pressure': latest['pressure'] - np.random.uniform(0.5, 2.0),  # ç®åå¤ç?
                'lat_diff': lat_diff,
                'lon_diff': lon_diff,
                'speed_diff': wind_diff,
                'hour': next_timestamp.hour,
                'day_of_year': next_timestamp.timetuple().tm_yday,
                'lat_lag_1': latest['latitude'],
                'lon_lag_1': latest['longitude'],
                'wind_lag_1': latest['wind_speed'],
                'lat_lag_2': current_data.iloc[-2]['latitude'] if len(current_data) > 1 else latest['latitude'],
                'lon_lag_2': current_data.iloc[-2]['longitude'] if len(current_data) > 1 else latest['longitude'],
                'wind_lag_2': current_data.iloc[-2]['wind_speed'] if len(current_data) > 1 else latest['wind_speed']
            }

            # æ·»å å°é¢æµç»æ?
            predictions.append(next_point)

            # æ·»å å°å½åæ°æ®ç¨äºä¸ä¸æ­¥é¢æµ?
            next_df = pd.DataFrame([next_point])
            current_data = pd.concat([current_data, next_df], ignore_index=True)

        self.predicted_path = pd.DataFrame(predictions)
        print("è·¯å¾é¢æµå®æ")
        return self.predicted_path

    def plot_typhoon_path(self, typhoon_id=None, ax=None):
        """ç»å¶å°é£è·¯å¾å?"""
        if not self.data_loaded:
            self.fetch_typhoon_data()

        if ax is None:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

        # è®¾ç½®å°å¾èå´ï¼ä¸ç»?100-160åº¦ï¼åçº¬5-40åº¦ï¼
        ax.set_extent([100, 160, 5, 40], crs=ccrs.PlateCarree())

        # æ·»å å°å¾ç¹å¾
        ax.add_feature(cfeature.LAND)
        ax.add_feature(cfeature.OCEAN)
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, linestyle=':')
        ax.add_feature(cfeature.LAKES, alpha=0.5)
        ax.add_feature(cfeature.RIVERS)
        ax.gridlines(draw_labels=True)

        # éæ©ç¹å®å°é£æææå°é£?
        if typhoon_id:
            typhoon_data = self.data[self.data['typhoon_id'] == typhoon_id]
            if typhoon_data.empty:
                raise ValueError(f"æ¾ä¸å°å°é£? {typhoon_id} çæ°æ?")
            title = f"å°é£ {typhoon_id} è·¯å¾"
        else:
            typhoon_data = self.data
            title = "åå²å°é£è·¯å¾"

        # ç»å¶å°é£è·¯å¾
        for tid, group in typhoon_data.groupby('typhoon_id'):
            ax.plot(group['longitude'], group['latitude'],
                    marker='o', markersize=4, transform=ccrs.PlateCarree(),
                    label=tid)

            # æ è®°èµ·ç¹åç»ç?
            start = group.iloc[0]
            end = group.iloc[-1]
            ax.text(start['longitude'], start['latitude'], 'èµ·ç¹',
                    fontsize=10, weight='bold', transform=ccrs.PlateCarree())
            ax.text(end['longitude'], end['latitude'], 'ç»ç¹',
                    fontsize=10, weight='bold', transform=ccrs.PlateCarree())

        # æ·»å é¢æµè·¯å¾
        if self.predicted_path is not None and not self.predicted_path.empty:
            ax.plot(self.predicted_path['longitude'], self.predicted_path['latitude'],
                    'r--', marker='x', markersize=6, linewidth=2,
                    transform=ccrs.PlateCarree(), label='é¢æµè·¯å¾')

            # æ è®°é¢æµèµ·ç¹
            start_pred = self.predicted_path.iloc[0]
            ax.text(start_pred['longitude'], start_pred['latitude'], 'é¢æµèµ·ç¹',
                    fontsize=10, weight='bold', color='red',
                    transform=ccrs.PlateCarree())

        ax.set_title(title)
        # åªæå¨æå¯æ¾ç¤ºçæ ç­¾æ¶ææ·»å å¾ä¾
        if len(ax.get_legend_handles_labels()[0]) > 0:
            ax.legend()

        return ax

    def get_typhoon_data(self, typhoon_id):
        """è·åå°é£æ°æ®ç¨äºå¨ç»çæ"""
        if not self.data_loaded:
            self.fetch_typhoon_data()

        typhoon_data = self.data[self.data['typhoon_id'] == typhoon_id]
        if typhoon_data.empty:
            raise ValueError(f"æ¾ä¸å°å°é£? {typhoon_id} çæ°æ?")

        return typhoon_data

    def prepare_animation(self, typhoon_id, ax):
        """åå¤å¨ç»åç´ ï¼è¿åå¨ç»æéçå¯¹è±?"""
        typhoon_data = self.get_typhoon_data(typhoon_id)

        # åå§ååç´?
        line, = ax.plot([], [], 'b-', transform=ccrs.PlateCarree(), label='è·¯å¾')
        point, = ax.plot([], [], 'ro', markersize=8, transform=ccrs.PlateCarree(), label='å½åä½ç½®')
        timestamp_text = ax.text(0.05, 0.95, '', transform=ax.transAxes,
                                 fontsize=12, bbox=dict(facecolor='white', alpha=0.7))

        # æ·»å é¢æµè·¯å¾
        if self.predicted_path is not None and not self.predicted_path.empty:
            ax.plot(self.predicted_path['longitude'], self.predicted_path['latitude'],
                    'r--', marker='x', markersize=6, linewidth=2,
                    transform=ccrs.PlateCarree(), label='é¢æµè·¯å¾')

        def init():
            line.set_data([], [])
            point.set_data([], [])
            timestamp_text.set_text('')
            return line, point, timestamp_text

        def animate(i):
            # æ´æ°åå²è·¯å¾
            x = typhoon_data['longitude'].iloc[:i + 1]
            y = typhoon_data['latitude'].iloc[:i + 1]
            line.set_data(x, y)

            # æ´æ°å½åä½ç½®
            point.set_data([x.iloc[-1]], [y.iloc[-1]])

            # æ´æ°æ¶é´æ?
            ts = typhoon_data['timestamp'].iloc[i]
            wind_speed = typhoon_data['wind_speed'].iloc[i] if 'wind_speed' in typhoon_data.columns else "N/A"
            timestamp_text.set_text(f"æ¶é´: {ts.strftime('%Y-%m-%d %H:%M')}\n"
                                    f"ä½ç½®: ({y.iloc[-1]:.2f}Â°N, {x.iloc[-1]:.2f}Â°E)\n"
                                    f"é£é?: {wind_speed:.1f} km/h")

            return line, point, timestamp_text

        return init, animate, len(typhoon_data)

    def get_intensity_data(self, typhoon_id):
        """è·åå°é£å¼ºåº¦æ°æ®"""
        if not self.data_loaded:
            self.fetch_typhoon_data()

        typhoon_data = self.data[self.data['typhoon_id'] == typhoon_id]
        if typhoon_data.empty:
            return pd.DataFrame()

        return typhoon_data[['timestamp', 'wind_speed', 'pressure']]

    def plot_typhoon_with_intensity(self, typhoon_id=None, fig=None):
        """ç»å¶å°é£è·¯å¾åå¼ºåº¦å¾è¡¨ï¼ä»å¨æ¾ç¤ºæ¶è½¬æ¢é£éåä½ä¸ºèï¼"""
        if fig is None:
            fig = plt.figure(figsize=(16, 8))

        # åå»ºç½æ ¼å¸å±
        gs = fig.add_gridspec(1, 2, width_ratios=[2, 1])

        # è·¯å¾å¾ï¼ä¿æä¸åï¼?
        ax_path = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
        self.plot_typhoon_path(typhoon_id, ax=ax_path)

        # å¼ºåº¦å?
        ax_intensity = fig.add_subplot(gs[1])

        if typhoon_id:
            intensity_data = self.get_intensity_data(typhoon_id)  # è¿éä»ç¶è·ååå§æ°æ®ï¼km/hï¼?
            if not intensity_data.empty:
                # ä»å¨ç»å¾æ¶è½¬æ¢åä½ï¼km/h â? knotsï¼?
                wind_speed_knots = intensity_data['wind_speed'] / 1.852

                # ç»å¶é£éæ²çº¿ï¼æ¾ç¤ºä¸ºèï¼?
                ax_intensity.plot(intensity_data['timestamp'],
                                  wind_speed_knots,  # ä½¿ç¨è½¬æ¢åçå?
                                  'b-', label='å¼ºåº¦ (è?)')

                # æ°åæ²çº¿ä¿æä¸åï¼ä»ä½¿ç¨hPaï¼?
                ax_pressure = ax_intensity.twinx()
                ax_pressure.plot(intensity_data['timestamp'],
                                 intensity_data['pressure'],
                                 'r-', label='æ°å (hPa)')

                # è®¾ç½®æ ç­¾ï¼é£éåä½æ¹ä¸ºèï¼?
                ax_intensity.set_xlabel('æ¶é´')
                ax_intensity.set_ylabel('å¼ºåº¦ (è?)', color='b')
                ax_pressure.set_ylabel('æ°å (hPa)', color='r')
                ax_intensity.set_title(f'å°é£ {typhoon_id} å¼ºåº¦åå')

                # ä¿æåæçæ¶é´å»åº¦è®¾ç½®ï¼6å°æ¶é´éï¼?
                hours_locator = plt.matplotlib.dates.HourLocator(interval=6)
                date_formatter = plt.matplotlib.dates.DateFormatter('%m-%d %H:%M')
                ax_intensity.xaxis.set_major_locator(hours_locator)
                ax_intensity.xaxis.set_major_formatter(date_formatter)

                # å¾ä¾æ´æ°åä½
                lines, labels = ax_intensity.get_legend_handles_labels()
                lines2, labels2 = ax_pressure.get_legend_handles_labels()
                ax_intensity.legend(lines + lines2, labels + labels2, loc='upper left')

                # ä¿æç½æ ¼çº¿ç­è§è§ææä¸å
                ax_intensity.grid(True, linestyle='--', alpha=0.6)

        return fig


class TyphoonApp:
    def __init__(self, root):
        self.root = root
        self.root.title("å°é£é¢æµä¸å¯è§åç³»ç»")
        self.root.geometry("1200x800")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.system = TyphoonSystem()
        self.threads = []

        # åå§å? available_years
        self.available_years = []  # ååå»ºç©ºåè¡¨

        # åå»ºä¸»æ¡æ?
        self.main_frame = ttk.Frame(root)
        self.main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # å·¦ä¾§æ§å¶é¢æ¿
        self.control_frame = ttk.LabelFrame(self.main_frame, text="æ§å¶é¢æ¿", width=250)
        self.control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # å³ä¾§æ¾ç¤ºé¢æ¿
        self.display_frame = ttk.LabelFrame(self.main_frame, text="å°é£è·¯å¾å¯è§å?")
        self.display_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # åå§åæ§å¶é¢æ?
        self.init_control_panel()

        # åå§åæ¾ç¤ºé¢æ?
        self.init_display_panel()

        # åå§åç¶ææ 
        self.status_var = tk.StringVar(value="å°±ç»ª")
        status_bar = ttk.Label(root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # æ«æå¯ç¨å¹´ä»½
        self.scan_available_years()

        # æ´æ°å¹´ä»½ä¸ææ¡?
        if hasattr(self, 'year_combo'):
            self.year_combo['values'] = self.available_years
            if self.available_years:
                self.year_var.set(self.available_years[-1])

    def scan_available_years(self):
        """æ«ææ°æ®ç®å½è·åå¯ç¨å¹´ä»½"""
        data_dir = self.system.data_dir

        if not os.path.exists(data_dir):
            self.update_status(f"æ°æ®ç®å½ä¸å­å?: {data_dir}")
            return

        for file in os.listdir(data_dir):
            if file.startswith("CH") and file.endswith("BST.txt"):
                try:
                    year = int(file[2:6])  # ä»æä»¶åæåå¹´ä»½
                    self.available_years.append(year)
                except ValueError:
                    continue

        self.available_years = sorted(set(self.available_years))
        print(f"æ¾å°å¯ç¨å¹´ä»½: {self.available_years}")

    def init_control_panel(self):
        """åå§åæ§å¶é¢æ?"""
        # æ°æ®å è½½é¨å
        data_frame = ttk.LabelFrame(self.control_frame, text="æ°æ®ç®¡ç")
        data_frame.pack(fill=tk.X, padx=5, pady=5)

        # æ·»å æ°æ®ç®å½éæ©
        ttk.Label(data_frame, text="æ°æ®ç®å½:").pack(anchor=tk.W)
        dir_frame = ttk.Frame(data_frame)
        dir_frame.pack(fill=tk.X, pady=3)

        self.dir_var = tk.StringVar(value="D:/Typhoon/CMABSTdata")
        dir_entry = ttk.Entry(dir_frame, textvariable=self.dir_var)
        dir_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        ttk.Button(dir_frame, text="æµè§", width=6,
                   command=self.select_data_dir).pack(side=tk.RIGHT)

        # æ·»å å¹´ä»½éæ©
        ttk.Label(data_frame, text="éæ©å¹´ä»½:").pack(anchor=tk.W)
        self.year_var = tk.StringVar()
        self.year_combo = ttk.Combobox(data_frame, textvariable=self.year_var)  # ä¿å­ä¸ºself.year_combo
        self.year_combo.pack(fill=tk.X, pady=3)

        # è¿éææ¶ä¸è®¾ç½®å¼ï¼ç¨åæ«æå®å¹´ä»½åè®¾ç½®

        ttk.Button(data_frame, text="å è½½å°é£æ°æ®", command=self.load_data).pack(fill=tk.X, pady=3)
        ttk.Button(data_frame, text="é¢å¤çæ°æ?", command=self.preprocess_data).pack(fill=tk.X, pady=3)

        # æ¨¡åè®­ç»é¨å
        model_frame = ttk.LabelFrame(self.control_frame, text="æ¨¡åè®­ç»")
        model_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(model_frame, text="è®­ç»é¢æµæ¨¡å", command=self.train_model).pack(fill=tk.X, pady=3)

        # å°é£éæ©é¨å
        typhoon_frame = ttk.LabelFrame(self.control_frame, text="å°é£éæ©")
        typhoon_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(typhoon_frame, text="éæ©å°é£ID:").pack(anchor=tk.W)
        self.typhoon_var = tk.StringVar()
        typhoon_combo = ttk.Combobox(typhoon_frame, textvariable=self.typhoon_var)
        typhoon_combo.pack(fill=tk.X, pady=3)
        self.typhoon_combo = typhoon_combo

        ttk.Button(typhoon_frame, text="æ¾ç¤ºå°é£è·¯å¾", command=self.show_typhoon).pack(fill=tk.X, pady=3)

        # é¢æµé¨å
        predict_frame = ttk.LabelFrame(self.control_frame, text="è·¯å¾é¢æµ")
        predict_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(predict_frame, text="é¢æµæ­¥æ° (6å°æ¶/æ­?):").pack(anchor=tk.W)
        self.steps_var = tk.StringVar(value="12")
        steps_entry = ttk.Entry(predict_frame, textvariable=self.steps_var)
        steps_entry.pack(fill=tk.X, pady=3)

        ttk.Button(predict_frame, text="é¢æµæªæ¥è·¯å¾", command=self.predict_path).pack(fill=tk.X, pady=3)

        # å¨ç»æ§å¶
        anim_frame = ttk.LabelFrame(self.control_frame, text="è·¯å¾å¨ç»")
        anim_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Button(anim_frame, text="æ­æ¾è·¯å¾å¨ç»", command=self.play_animation).pack(fill=tk.X, pady=3)
        ttk.Button(anim_frame, text="ä¿å­å¨ç»", command=self.save_animation).pack(fill=tk.X, pady=3)

    def select_data_dir(self):
        """éæ©æ°æ®ç®å½"""
        dir_path = filedialog.askdirectory(initialdir=self.dir_var.get())
        if dir_path:
            self.dir_var.set(dir_path)
            self.system.set_data_dir(dir_path)
            self.scan_available_years()

            # æ´æ°å¹´ä»½ä¸ææ¡?
            self.year_combo['values'] = self.available_years
            if self.available_years:
                self.year_var.set(self.available_years[-1])

    def init_display_panel(self):
        """åå§åæ¾ç¤ºé¢æ?"""
        # åå»ºç»å¸ç¨äºæ¾ç¤ºå°å¾
        self.fig = plt.figure(figsize=(16, 8))
        self.ax = self.fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

        # è®¾ç½®å°å¾èå´ï¼æ©å±è³ä¸ç»100-160åº¦ï¼åçº¬5-40åº¦ï¼
        self.ax.set_extent([100, 160, 5, 40], crs=ccrs.PlateCarree())

        # æ·»å å°å¾ç¹å¾
        self.ax.add_feature(cfeature.LAND)
        self.ax.add_feature(cfeature.OCEAN)
        self.ax.add_feature(cfeature.COASTLINE)
        self.ax.add_feature(cfeature.BORDERS, linestyle=':')
        self.ax.add_feature(cfeature.LAKES, alpha=0.5)
        self.ax.add_feature(cfeature.RIVERS)
        self.ax.gridlines(draw_labels=True)
        self.ax.set_title("å°é£è·¯å¾é¢æµç³»ç»")

        # å°matplotlibå¾å½¢åµå¥å°Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.display_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def load_data(self):
        """å è½½å°é£æ°æ®"""
        if self.system.data_loaded:
            messagebox.showinfo("æç¤º", "æ°æ®å·²å è½½ï¼æ ééå¤å è½½")
            return

        # è·åéå®çå¹´ä»?
        try:
            year = int(self.year_var.get())
        except ValueError:
            messagebox.showerror("éè¯¯", "è¯·éæ©ææçå¹´ä»?")
            return

        # æ´æ°æ°æ®ç®å½
        self.system.set_data_dir(self.dir_var.get())

        def load_task():
            try:
                self.system.fetch_typhoon_data(year)
                typhoon_ids = self.system.typhoon_list
                self.root.after(0, self.update_after_load, typhoon_ids)
            except Exception as e:
                self.root.after(0, self.update_status, f"æ°æ®å è½½å¤±è´¥: {str(e)}")
                self.root.after(0, messagebox.showerror, "éè¯¯", f"å è½½æ°æ®æ¶åºé?: {str(e)}")

        self.status_var.set(f"æ­£å¨å è½½{year}å¹´å°é£æ°æ?...")
        thread = threading.Thread(target=load_task)
        thread.daemon = True
        thread.start()
        self.threads.append(thread)

    def update_after_load(self, typhoon_ids):
        """å è½½æ°æ®åæ´æ°UI"""
        self.typhoon_combo['values'] = typhoon_ids
        if typhoon_ids:
            self.typhoon_var.set(typhoon_ids[0])
        self.status_var.set(f"æ°æ®å è½½å®æï¼å± {len(self.system.data)} æ¡è®°å½?")
        self.show_all_typhoons()

    def update_status(self, message):
        self.status_var.set(message)

    def preprocess_data(self):
        """é¢å¤çæ°æ?"""
        if not self.system.data_loaded:
            messagebox.showwarning("è­¦å", "è¯·åå è½½æ°æ®")
            return

        if self.system.data_processed:
            messagebox.showinfo("æç¤º", "æ°æ®å·²é¢å¤çï¼æ ééå¤å¤ç")
            return

        def preprocess_task():
            try:
                self.system.preprocess_data()
                self.root.after(0, self.update_status, "æ°æ®é¢å¤çå®æ?")
            except Exception as e:
                self.root.after(0, self.update_status, f"é¢å¤çå¤±è´?: {str(e)}")
                self.root.after(0, messagebox.showerror, "éè¯¯", f"é¢å¤çæ°æ®æ¶åºé: {str(e)}")

        self.status_var.set("æ­£å¨é¢å¤çæ°æ?...")
        thread = threading.Thread(target=preprocess_task)
        thread.daemon = True
        thread.start()
        self.threads.append(thread)

    def train_model(self):
        """è®­ç»æ¨¡å"""
        if not self.system.data_processed:
            messagebox.showwarning("è­¦å", "è¯·åé¢å¤çæ°æ?")
            return

        if self.system.models_trained:
            messagebox.showinfo("æç¤º", "æ¨¡åå·²è®­ç»ï¼æ ééå¤è®­ç»")
            return

        def train_task():
            try:
                self.system.train_models()
                self.root.after(0, self.update_status, "æ¨¡åè®­ç»å®æ")
            except Exception as e:
                self.root.after(0, self.update_status, f"è®­ç»å¤±è´¥: {str(e)}")
                self.root.after(0, messagebox.showerror, "éè¯¯", f"è®­ç»æ¨¡åæ¶åºé?: {str(e)}")

        self.status_var.set("æ­£å¨è®­ç»æ¨¡å...")
        thread = threading.Thread(target=train_task)
        thread.daemon = True
        thread.start()
        self.threads.append(thread)

    def show_all_typhoons(self):
        """æ¾ç¤ºææå°é£è·¯å¾?"""
        try:
            self.ax.clear()
            self.system.plot_typhoon_path(ax=self.ax)
            self.canvas.draw()
        except Exception as e:
            self.update_status(f"æ¾ç¤ºå¤±è´¥: {str(e)}")
            messagebox.showerror("éè¯¯", f"æ¾ç¤ºå°é£è·¯å¾æ¶åºé?: {str(e)}")

    def show_typhoon(self):
        """æ¾ç¤ºéå®å°é£è·¯å¾åå¼ºåº¦ï¼6å°æ¶ä¸ºæ¶é´å»åº¦é´éï¼"""
        typhoon_id = self.typhoon_var.get()
        if not typhoon_id:
            messagebox.showwarning("è­¦å", "è¯·éæ©å°é£ID")
            return

        try:
            self.fig.clear()

            # æ¸é¤é¢æµè·¯å¾
            self.system.predicted_path = None

            # è°ç¨ç³»ç»æ¹æ³è·åç»å¾
            self.system.plot_typhoon_with_intensity(typhoon_id, fig=self.fig)

            # è·åææå­å?
            axes = self.fig.get_axes()

            # å¼ºåº¦å¾éå¸¸æ¯ç¬¬äºä¸ªå­å¾ï¼ç´¢å¼?1ï¼?
            if len(axes) > 1:
                ax_intensity = axes[1]

                # è®¾ç½®6å°æ¶ä¸ºé´éçå®ä½å?
                hours_locator = plt.matplotlib.dates.HourLocator(interval=6)
                date_formatter = plt.matplotlib.dates.DateFormatter('%m-%d %H:%M')

                ax_intensity.xaxis.set_major_locator(hours_locator)
                ax_intensity.xaxis.set_major_formatter(date_formatter)

                # èªå¨æè½¬æ¥ææ ç­¾
                self.fig.autofmt_xdate(rotation=45)

                # æ·»å ç½æ ¼çº?
                ax_intensity.grid(True, linestyle='--', alpha=0.6)

                # è°æ´å¸å±
                self.fig.tight_layout()

            self.canvas.draw()
            self.status_var.set(f"æ¾ç¤ºå°é£ {typhoon_id} è·¯å¾åå¼ºåº¦ï¼6å°æ¶å»åº¦ï¼?")

        except Exception as e:
            self.update_status(f"æ¾ç¤ºå¤±è´¥: {str(e)}")
            messagebox.showerror("éè¯¯", f"æ¾ç¤ºå°é£è·¯å¾æ¶åºé?: {str(e)}")
            # åºéæ¶æ¸é¤å¾è¡?
            self.fig.clear()
            self.canvas.draw()

    def predict_path(self):
        """é¢æµè·¯å¾"""
        typhoon_id = self.typhoon_var.get()
        if not typhoon_id:
            messagebox.showwarning("è­¦å", "è¯·éæ©å°é£ID")
            return

        if not self.system.models_trained:
            messagebox.showwarning("è­¦å", "è¯·åè®­ç»æ¨¡å")
            return

        try:
            steps = int(self.steps_var.get())
            if steps <= 0:
                raise ValueError("æ­¥æ°å¿é¡»ä¸ºæ­£æ´æ°")
        except ValueError as e:
            messagebox.showerror("éè¯¯", f"æ æçæ­¥æ?: {str(e)}")
            return

        # è·åéå®å°é£çæåä¸ä¸ªæ°æ®ç¹ä½ä¸ºé¢æµèµ·ç¹
        typhoon_data = self.system.data[self.system.data['typhoon_id'] == typhoon_id]
        if len(typhoon_data) < 3:
            messagebox.showwarning("è­¦å", "æ°æ®ä¸è¶³ï¼éè¦è³å°?3ä¸ªæ¶é´ç¹")
            return

        # ä½¿ç¨æåä¸ä¸ªç¹
        start_data = typhoon_data.iloc[-3:].copy()

        # é¢æµè·¯å¾
        try:
            # æ¸é¤ä¹åçé¢æµè·¯å¾?
            self.system.predicted_path = None

            # è¿è¡é¢æµ
            self.system.current_typhoon = typhoon_id
            predicted = self.system.predict_typhoon_path(start_data, steps=steps)

            # åå»ºæ°å¾å½¢æ¾ç¤ºé¢æµç»æ?
            self.fig.clear()

            # ç»å¶åå«é¢æµè·¯å¾çå¾å½?
            self.system.plot_typhoon_with_intensity(typhoon_id, fig=self.fig)

            # å¨è·¯å¾å¾ä¸æ·»å é¢æµè·¯å¾?
            ax_path = self.fig.axes[0]  # ç¬¬ä¸ä¸ªå­å¾æ¯è·¯å¾å?
            if self.system.predicted_path is not None:
                ax_path.plot(self.system.predicted_path['longitude'],
                             self.system.predicted_path['latitude'],
                             'r--', marker='x', markersize=6, linewidth=2,
                             transform=ccrs.PlateCarree(), label='é¢æµè·¯å¾')
                ax_path.legend()

            self.canvas.draw()
            self.status_var.set(f"å°é£ {typhoon_id} æªæ¥ {steps * 6} å°æ¶è·¯å¾é¢æµå®æ")
        except Exception as e:
            self.update_status(f"é¢æµå¤±è´¥: {str(e)}")
            messagebox.showerror("éè¯¯", f"é¢æµè·¯å¾æ¶åºé?: {str(e)}")
            # åºéæ¶æ¸é¤å¾è¡?
            self.fig.clear()
            self.canvas.draw()

    def play_animation(self):
        """æ­æ¾è·¯å¾å¨ç»"""
        typhoon_id = self.typhoon_var.get()
        if not typhoon_id:
            messagebox.showwarning("è­¦å", "è¯·éæ©å°é£ID")
            return

        # åå»ºæ°å¾å½?
        anim_window = tk.Toplevel(self.root)
        anim_window.title(f"å°é£ {typhoon_id} è·¯å¾å¨ç»")
        anim_window.geometry("1000x800")

        try:
            self.status_var.set(f"æ­£å¨åå¤å°é£ {typhoon_id} è·¯å¾å¨ç»...")

            # Create figure and canvas in the main thread
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

            # Set up the map (æ©å±è³ä¸ç»?100-160åº¦ï¼åçº¬5-40åº?)
            ax.set_extent([100, 160, 5, 40], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.LAND)
            ax.add_feature(cfeature.OCEAN)
            ax.add_feature(cfeature.COASTLINE)
            ax.gridlines(draw_labels=True)

            # Prepare animation elements
            init, animate, frames = self.system.prepare_animation(typhoon_id, ax)

            # Create animation
            ani = FuncAnimation(fig, animate, frames=frames,
                                init_func=init, blit=True, interval=200)

            plt.title(f"å°é£ {typhoon_id} è·¯å¾å¨ç»")
            plt.tight_layout()

            # Embed in Tkinter window
            canvas = FigureCanvasTkAgg(fig, master=anim_window)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            # Add close button
            close_btn = ttk.Button(anim_window, text="å³é­", command=anim_window.destroy)
            close_btn.pack(pady=5)

            self.status_var.set(f"å¨ç»åå¤å®æ")
        except Exception as e:
            self.status_var.set(f"å¨ç»çæå¤±è´¥: {str(e)}")
            messagebox.showerror("éè¯¯", f"çæå¨ç»æ¶åºé?: {str(e)}")
            anim_window.destroy()

    def save_animation(self):
        """ä¿å­å¨ç»å°æä»?"""
        typhoon_id = self.typhoon_var.get()
        if not typhoon_id:
            messagebox.showwarning("è­¦å", "è¯·éæ©å°é£ID")
            return

        def save_task():
            try:
                self.root.after(0, self.status_var.set, f"æ­£å¨ä¿å­å°é£ {typhoon_id} è·¯å¾å¨ç»...")

                # å¨åå°çº¿ç¨ä¸­åå»ºå¨ç»
                fig = plt.figure(figsize=(10, 8))
                ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())

                # è®¾ç½®å°å¾èå´ (æ©å±è³ä¸ç»?100-160åº¦ï¼åçº¬5-40åº?)
                ax.set_extent([100, 160, 5, 40], crs=ccrs.PlateCarree())
                ax.add_feature(cfeature.LAND)
                ax.add_feature(cfeature.OCEAN)
                ax.add_feature(cfeature.COASTLINE)
                ax.gridlines(draw_labels=True)

                init, animate, frames = self.system.prepare_animation(typhoon_id, ax)

                ani = FuncAnimation(fig, animate, frames=frames,
                                    init_func=init, blit=True, interval=200)

                plt.title(f"å°é£ {typhoon_id} è·¯å¾å¨ç»")
                plt.tight_layout()

                # åå»ºä¿å­ç®å½
                save_dir = "typhoon_animations"
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)

                # çææä»¶å?
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(save_dir, f"typhoon_{typhoon_id}_{timestamp}.gif")

                # ä¿å­å¨ç»
                ani.save(filename, writer='pillow', fps=5)
                plt.close(fig)  # å³é­å¾å½¢éæ¾åå­

                self.root.after(0, self.status_var.set, f"å¨ç»å·²ä¿å­ä¸º {filename}")
                self.root.after(0, messagebox.showinfo, "æå", f"å¨ç»å·²ä¿å­ä¸º {filename}")
            except Exception as e:
                self.root.after(0, self.status_var.set, f"ä¿å­å¤±è´¥: {str(e)}")
                self.root.after(0, messagebox.showerror, "éè¯¯", f"ä¿å­å¨ç»æ¶åºé?: {str(e)}")

        self.status_var.set(f"æ­£å¨çæå¨ç»...")
        thread = threading.Thread(target=save_task)
        thread.daemon = True
        thread.start()
        self.threads.append(thread)

    def on_closing(self):
        """çªå£å³é­æ¶çå¤ç"""
        # ç»æ­¢ææåå°çº¿ç¨?
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=1.0)  # ç­å¾çº¿ç¨ç»æï¼æå¤?1ç§?

        # å³é­åºç¨
        self.root.destroy()
        sys.exit(0)


if __name__ == "__main__":
    root = tk.Tk()
    app = TyphoonApp(root)
    root.mainloop()