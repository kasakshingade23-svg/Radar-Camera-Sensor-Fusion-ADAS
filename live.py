"""Start a dedicated CARLA server before running this script."""
import csv
import math
import queue
from datetime import datetime
from pathlib import Path

import carla
import cv2
import numpy as np
from ultralytics import YOLO
from fusion import WIDTH, HEIGHT, project, associate, WarningMonitor


def same_frame(stream, frame):
    while True:
        item = stream.get(timeout=15)
        if item.frame >= frame:
            if item.frame != frame:
                raise RuntimeError(f'Missing sensor frame {frame}')
            return item


def straight_site(world):
    road = world.get_map()
    for spawn in road.get_spawn_points():
        start = road.get_waypoint(spawn.location)
        if start.is_junction:
            continue
        points = [start]
        for _ in range(45):
            following = points[-1].next(1)
            if len(following) != 1 or following[0].is_junction:
                break
            point = following[0]
            angle = (point.transform.rotation.yaw-start.transform.rotation.yaw+180)%360-180
            if abs(angle) > 2:
                break
            points.append(point)
        if len(points) == 46:
            return points
    raise RuntimeError('Need 45 m of straight road. Try Town10HD_Opt.')


def pose(wp):
    transform = wp.transform
    transform.location.z += 0.45
    return transform


def main():
    detector = YOLO('yolov8n.pt')
    client = carla.Client('localhost', 2000)
    client.set_timeout(20)
    world = client.get_world()
    before = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    actors = []
    sensors = []
    out = Path('runs') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    try:
        world.apply_settings(settings)
        route = straight_site(world)
        library = world.get_blueprint_library()
        vehicle = library.find('vehicle.tesla.model3')
        def spawn(wp):
            actor = world.spawn_actor(vehicle, pose(wp))
            actors.append(actor)
            actor.set_simulate_physics(False)
            return actor
        ego = spawn(route[0])
        lead = spawn(route[43])
        adjacent = route[28].get_right_lane()
        if adjacent and adjacent.lane_type == carla.LaneType.Driving and adjacent.lane_id * route[28].lane_id > 0:
            spawn(adjacent)
        mount = carla.Transform(carla.Location(x=1.7, z=1.4))
        def sensor(name, attributes):
            bp = library.find(name)
            for key, value in attributes.items():
                bp.set_attribute(key, str(value))
            actor = world.spawn_actor(bp, mount, attach_to=ego)
            sensors.append(actor)
            stream = queue.Queue()
            actor.listen(stream.put)
            return stream
        camera = sensor('sensor.camera.rgb', dict(image_size_x=WIDTH, image_size_y=HEIGHT, fov=90))
        radar = sensor('sensor.other.radar', dict(horizontal_fov=55, vertical_fov=12, points_per_second=12000, range=65))
        monitor = WarningMonitor()
        errors = []
        with (out/'frames.csv').open('w', newline='') as file:
            log = csv.writer(file)
            log.writerow(['frame','sensor_to_lead_rear_m','estimated_forward_m','ttc_s','warning'])
            for step in range(37):
                ego.set_transform(pose(route[step]))
                frame = world.tick()
                rgb = same_frame(camera, frame)
                scan = same_frame(radar, frame)
                image = np.frombuffer(rgb.raw_data, np.uint8).reshape(HEIGHT,WIDTH,4)[:,:,:3].copy()
                result = detector.predict(image, classes=[2,5,7], verbose=False)[0]
                boxes = result.boxes.xyxy.cpu().tolist()
                hits = [p for d in scan if (p := project(d.depth,d.azimuth,d.altitude)) is not None]
                estimates = associate(boxes,hits)
                distance, ttc, alarm = monitor.update(rgb.timestamp, estimates)
                # Scoring only: nearest forward coordinate of the lead bounding box.
                inverse = np.array(rgb.transform.get_inverse_matrix())
                truth = min((inverse @ [p.x,p.y,p.z,1])[0] for p in
                            lead.bounding_box.get_world_vertices(lead.get_transform()))
                if distance is not None:
                    errors.append(abs(distance-truth))
                log.writerow([frame, truth, distance, ttc, int(alarm)])
                for u,v,_,_ in hits:
                    if 0 <= u < WIDTH and 0 <= v < HEIGHT:
                        cv2.circle(image,(int(u),int(v)),2,(0,200,255),-1)
                for box, est in zip(boxes,estimates):
                    l,t,r,b = map(int,box)
                    cv2.rectangle(image,(l,t),(r,b),(0,220,100),2)
                    if est:
                        cv2.putText(image,f'{est[0]:.1f} m',(l,max(20,t-4)),0,.65,(0,220,100),2)
                label = 'NO FUSED TARGET' if distance is None else 'TRACKING'
                if ttc is not None:
                    label = f'{"WARNING" if alarm else "TRACKING"}  TTC {ttc:.1f} s'
                cv2.putText(image,label,(20,38),0,1,(40,40,255) if alarm else (255,255,255),2)
                if not cv2.imwrite(str(out/f'{step:03}.jpg'), image):
                    raise IOError('Could not save demo frame')
        print(f'{out}: estimates on {len(errors)}/37 frames.')
        if errors:
            print(f'Mean absolute longitudinal error on estimated frames: {np.mean(errors):.2f} m')
    finally:
        try:
            for s in reversed(sensors):
                s.stop()
                s.destroy()
            for a in reversed(actors):
                a.destroy()
        finally:
            world.apply_settings(before)
if __name__ == '__main__':
    main()
