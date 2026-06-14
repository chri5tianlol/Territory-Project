import math
import json
import os
from datetime import datetime

def calculate_ground_sample_distance(drone_height_m, fov_deg, image_width_px):
    """
    Calculates the Ground Sample Distance (GSD) - the physical size of one pixel.
    
    Args:
        drone_height_m (float): Height of the drone in meters.
        fov_deg (float): Horizontal Field of View of the camera in degrees.
        image_width_px (int): Width of the image in pixels.
        
    Returns:
        float: Size of one pixel in meters (width/height of the pixel on ground).
    """
    # Calculate the total width of the ground covered by the image
    # Width = 2 * Height * tan(FOV/2)
    fov_rad = math.radians(fov_deg)
    ground_width_m = 2 * drone_height_m * math.tan(fov_rad / 2)
    
    # GSD = Ground Width / Image Width in Pixels
    gsd = ground_width_m / image_width_px
    return gsd

def calculate_fire_area(fire_pixel_count, gsd):
    """
    Calculates the estimated real-world area of the fire.
    
    Args:
        fire_pixel_count (int): Number of pixels detected as fire.
        gsd (float): Ground Sample Distance (meters per pixel).
        
    Returns:
        float: Estimated area in square meters.
    """
    pixel_area_m2 = gsd * gsd
    total_area_m2 = fire_pixel_count * pixel_area_m2
    return total_area_m2


def extract_exif_gps(image_pil):
    """
    Extracts GPS coordinates and altitude from image EXIF metadata.

    Works with DJI drones, smartphones, and any camera that embeds GPS.

    Args:
        image_pil (PIL.Image): The uploaded image.

    Returns:
        dict or None: {'lat': float, 'lon': float, 'altitude': float|None}
                      Returns None if no GPS data found.
    """
    from PIL.ExifTags import TAGS, GPSTAGS

    try:
        exif_data = image_pil._getexif()
        if exif_data is None:
            return None
    except (AttributeError, Exception):
        return None

    # Find the GPSInfo tag
    gps_info = {}
    for tag_id, value in exif_data.items():
        tag = TAGS.get(tag_id, tag_id)
        if tag == 'GPSInfo':
            for gps_tag_id, gps_value in value.items():
                gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                gps_info[gps_tag] = gps_value

    if not gps_info:
        return None

    def _convert_to_degrees(value):
        """Convert GPS coordinates from EXIF format to decimal degrees."""
        d = float(value[0])
        m = float(value[1])
        s = float(value[2])
        return d + (m / 60.0) + (s / 3600.0)

    try:
        lat = _convert_to_degrees(gps_info['GPSLatitude'])
        if gps_info.get('GPSLatitudeRef', 'N') == 'S':
            lat = -lat

        lon = _convert_to_degrees(gps_info['GPSLongitude'])
        if gps_info.get('GPSLongitudeRef', 'E') == 'W':
            lon = -lon

        altitude = None
        if 'GPSAltitude' in gps_info:
            altitude = float(gps_info['GPSAltitude'])
            if gps_info.get('GPSAltitudeRef', b'\x00') == b'\x01':
                altitude = -altitude

        return {'lat': lat, 'lon': lon, 'altitude': altitude}
    except (KeyError, TypeError, ZeroDivisionError):
        return None


def compute_ground_footprint(lat, lon, height_m, hfov_deg, image_width_px, image_height_px):
    """
    Computes the exact geographic bounding box of what a drone camera sees.

    Uses the drone's GPS position, altitude, camera FOV, and image aspect
    ratio to calculate the ground footprint in lat/lon coordinates.

    Args:
        lat (float): Drone latitude (decimal degrees)
        lon (float): Drone longitude (decimal degrees)
        height_m (float): Drone altitude in meters AGL
        hfov_deg (float): Horizontal field of view in degrees
        image_width_px (int): Image width in pixels
        image_height_px (int): Image height in pixels

    Returns:
        dict: {'min_lat', 'max_lat', 'min_lon', 'max_lon',
               'ground_width_m', 'ground_height_m'}
    """
    # Ground dimensions in meters
    hfov_rad = math.radians(hfov_deg)
    ground_width_m = 2 * height_m * math.tan(hfov_rad / 2)

    # Derive vertical FOV from aspect ratio
    aspect = image_height_px / image_width_px
    ground_height_m = ground_width_m * aspect

    # Convert meters to lat/lon offsets
    # 1 degree latitude ≈ 111,320 meters (constant everywhere)
    # 1 degree longitude ≈ 111,320 * cos(lat) meters
    lat_rad = math.radians(lat)
    meters_per_deg_lat = 111320.0
    meters_per_deg_lon = 111320.0 * math.cos(lat_rad)

    half_lat_offset = (ground_height_m / 2) / meters_per_deg_lat
    half_lon_offset = (ground_width_m / 2) / meters_per_deg_lon

    return {
        'min_lat': lat - half_lat_offset,
        'max_lat': lat + half_lat_offset,
        'min_lon': lon - half_lon_offset,
        'max_lon': lon + half_lon_offset,
        'ground_width_m': ground_width_m,
        'ground_height_m': ground_height_m
    }

FIRE_RECORDS_FILE = "fire_records.json"

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance in meters between two points on the earth."""
    R = 6371000  # radius of Earth in meters
    phi_1 = math.radians(lat1)
    phi_2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2.0) ** 2 + math.cos(phi_1) * math.cos(phi_2) * math.sin(delta_lambda / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def update_fire_records(lat, lon, fire_detected):
    """Update local JSON database with fire detection status."""
    records = []
    if os.path.exists(FIRE_RECORDS_FILE):
        try:
            with open(FIRE_RECORDS_FILE, 'r') as f:
                records = json.load(f)
        except Exception:
            records = []
            
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    radius_m = 200 # within 200m is considered the same fire
    
    nearby_idx = -1
    for i, r in enumerate(records):
        if haversine_distance(lat, lon, r['lat'], r['lon']) <= radius_m:
            nearby_idx = i
            break
            
    if fire_detected:
        if nearby_idx != -1:
            # Update existing nearby fire
            records[nearby_idx]['last_updated'] = now_str
            records[nearby_idx]['active'] = True
            records[nearby_idx]['lat'] = lat
            records[nearby_idx]['lon'] = lon
        else:
            # New fire
            records.append({
                'id': len(records) + 1,
                'lat': lat,
                'lon': lon,
                'first_detected': now_str,
                'last_updated': now_str,
                'active': True
            })
    else:
        # No fire detected. If we are looking at a previously active fire area, mark it inactive.
        if nearby_idx != -1:
            records[nearby_idx]['last_updated'] = now_str
            records[nearby_idx]['active'] = False

    with open(FIRE_RECORDS_FILE, 'w') as f:
        json.dump(records, f, indent=4)

def get_active_fires():
    """Retrieve all active fire records."""
    if not os.path.exists(FIRE_RECORDS_FILE):
        return []
    try:
        with open(FIRE_RECORDS_FILE, 'r') as f:
            records = json.load(f)
        return [r for r in records if r.get('active', False)]
    except Exception:
        return []

def generate_folium_location_map(center_lat, center_lon, zoom_start=14, active_fires=None):
    """
    Creates a simple interactive Folium map with a marker at the drone position.
    Includes Default and Satellite tile layers. Also plots active fires.

    Args:
        center_lat (float): Latitude
        center_lon (float): Longitude
        zoom_start (int): Initial zoom level
        active_fires (list): List of active fire dicts.

    Returns:
        folium.Map: The interactive map object
    """
    import folium
    from folium import plugins

    # Create a figure to strictly enforce height and remove whitespace
    fig = folium.Figure(height=360)
    m = folium.Map(location=[center_lat, center_lon],
                   zoom_start=zoom_start,
                   tiles=None).add_to(fig)

    # Add Fullscreen button
    plugins.Fullscreen(
        position="topright",
        title="Expand map",
        title_cancel="Exit fullscreen",
        force_separate_button=True
    ).add_to(m)

    folium.TileLayer(
        tiles='OpenStreetMap',
        name='Default',
        control=True
    ).add_to(m)

    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Satellite',
        control=True
    ).add_to(m)

    bounds = [[center_lat, center_lon]]

    # Plot drone location
    folium.Marker(
        location=[center_lat, center_lon],
        popup=f'Drone: {center_lat:.6f}, {center_lon:.6f}',
        tooltip='Drone Location',
        icon=folium.Icon(color='blue', icon='plane', prefix='fa')
    ).add_to(m)

    # Plot active fires
    if active_fires:
        for fire in active_fires:
            popup_html = f'''
            <div style="font-family: monospace; font-size: 12px; width: 220px;">
                <b style="color: red;">&#x1F525; ACTIVE FIRE</b><br>
                <b>Lat/Lon:</b> {fire["lat"]:.6f}, {fire["lon"]:.6f}<br>
                <b>First Detected:</b> {fire["first_detected"]}<br>
                <b>Last Updated:</b> {fire["last_updated"]}
            </div>
            '''
            
            # Pin marker
            folium.Marker(
                location=[fire['lat'], fire['lon']],
                popup=folium.Popup(popup_html, max_width=250),
                tooltip='Active Fire (Pin)',
                icon=folium.Icon(color='red', icon='fire', prefix='fa')
            ).add_to(m)
            
            # Circle marker to increase clickable/hoverable area significantly
            folium.CircleMarker(
                location=[fire['lat'], fire['lon']],
                radius=15,
                color='red',
                weight=2,
                fill=True,
                fill_color='red',
                fill_opacity=0.3,
                tooltip='Active Fire Zone - Click for Info',
                popup=folium.Popup(popup_html, max_width=250)
            ).add_to(m)
            
            bounds.append([fire['lat'], fire['lon']])

    # Auto-fit map if there are multiple points
    if len(bounds) > 1:
        m.fit_bounds(bounds)

    folium.LayerControl().add_to(m)
    return m
