from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import random

import pandas as pd

random.seed(42)
base_dir = Path(__file__).resolve().parent / 'app' / 'samples'
base_dir.mkdir(parents=True, exist_ok=True)
training_rows = []
scoring_rows = []
warehouses = ['WH-01', 'WH-02', 'WH-03']
locations = ['BERLIN_SORT', 'MUNICH_SORT', 'HAMBURG_HUB', 'COLOGNE_HUB', 'DELIVERY_ZONE_A', 'DELIVERY_ZONE_B']
carriers = ['DHL', 'UPS', 'DPD']
routes = ['R-DE-01', 'R-DE-02', 'R-DE-03']
skus = ['SKU-LAPTOP', 'SKU-PHONE', 'SKU-SHOE', 'SKU-JACKET', 'SKU-CAMERA']
operators = ['OP-100', 'OP-101', 'OP-102', 'OP-103', 'OP-104']
segments = ['enterprise', 'mid_market', 'consumer']
start_time = datetime(2026, 1, 1, 8, 0, tzinfo=timezone.utc)
normal_item_events = ['picked', 'packed', 'handoff', 'in_transit', 'delivered']
normal_parcel_events = ['label_created', 'packed', 'hub_scan', 'out_for_delivery', 'delivered']

for order_number in range(1, 61):
    item_count = random.randint(1, 3)
    order_id = f'ORD-{order_number:04d}'
    parcel_id = f'PAR-{order_number:04d}'
    base_time = start_time + timedelta(hours=order_number * 3)
    carrier = random.choice(carriers)
    route_code = random.choice(routes)
    warehouse_id = random.choice(warehouses)
    customer_segment = random.choice(segments)
    total_weight = 0.0
    for item_index in range(item_count):
        product_id = f'ITEM-{order_number:04d}-{item_index + 1}'
        sku = random.choice(skus)
        quantity = random.randint(1, 2)
        expected_quantity = quantity
        weight = round(random.uniform(0.2, 3.0), 2)
        expected_weight = weight
        order_value = round(random.uniform(30, 1200), 2)
        total_weight += weight
        label = 'normal'
        event_time = base_time
        flow_locations = [warehouse_id, warehouse_id, 'HAMBURG_HUB', 'COLOGNE_HUB', 'DELIVERY_ZONE_A']
        flow_carrier = carrier
        flow_route = route_code
        flow_operator = random.choice(operators)
        event_sequence = list(normal_item_events)
        if random.random() < 0.12:
            label = 'fraud'
            anomaly_type = random.choice(['quantity_gap', 'weight_gap', 'rare_route', 'delay', 'repeat_event'])
            if anomaly_type == 'quantity_gap':
                expected_quantity = quantity + 1
                event_sequence = ['picked', 'packed', 'handoff', 'in_transit', 'delivered']
            elif anomaly_type == 'weight_gap':
                expected_weight = round(weight + random.uniform(0.5, 2.0), 2)
            elif anomaly_type == 'rare_route':
                flow_route = 'R-RARE-99'
                flow_locations = [warehouse_id, 'REMOTE_HUB', 'REMOTE_HUB', 'DELIVERY_ZONE_B', 'DELIVERY_ZONE_B']
                flow_carrier = 'RARE_CARRIER'
            elif anomaly_type == 'delay':
                event_sequence = ['picked', 'packed', 'handoff', 'in_transit', 'delivered']
            elif anomaly_type == 'repeat_event':
                event_sequence = ['picked', 'packed', 'packed', 'handoff', 'delivered']
        delay_minutes = 20
        for position, event_name in enumerate(event_sequence):
            event_time = base_time + timedelta(minutes=position * delay_minutes)
            if label == 'fraud' and event_name == 'in_transit' and random.random() < 0.5:
                event_time = event_time + timedelta(hours=18)
            training_rows.append({
                'timestamp': event_time.isoformat(),
                'entity_type': 'item',
                'entity_id': product_id,
                'product_id': product_id,
                'sku': sku,
                'parcel_id': parcel_id,
                'order_id': order_id,
                'event_type': event_name,
                'location': flow_locations[min(position, len(flow_locations) - 1)],
                'carrier': flow_carrier,
                'route_code': flow_route,
                'operator_id': flow_operator,
                'warehouse_id': warehouse_id,
                'quantity': quantity,
                'expected_quantity': expected_quantity,
                'weight': weight,
                'expected_weight': expected_weight,
                'order_value': order_value,
                'scan_confidence': round(random.uniform(0.72, 1.0), 2) if label == 'normal' else round(random.uniform(0.25, 0.88), 2),
                'customer_segment': customer_segment,
                'label': label,
            })
    parcel_label = 'normal'
    parcel_route = route_code
    parcel_carrier = carrier
    parcel_locations = [warehouse_id, warehouse_id, 'HAMBURG_HUB', 'COLOGNE_HUB', 'DELIVERY_ZONE_A']
    parcel_weight = round(total_weight + random.uniform(0.1, 1.1), 2)
    parcel_expected_weight = parcel_weight
    if random.random() < 0.1:
        parcel_label = 'fraud'
        parcel_route = 'R-RARE-99'
        parcel_carrier = 'RARE_CARRIER'
        parcel_locations = [warehouse_id, 'REMOTE_HUB', 'REMOTE_HUB', 'DELIVERY_ZONE_B', 'DELIVERY_ZONE_B']
        parcel_expected_weight = round(parcel_weight + random.uniform(0.7, 2.4), 2)
    for position, event_name in enumerate(normal_parcel_events):
        event_time = base_time + timedelta(minutes=position * 24)
        if parcel_label == 'fraud' and event_name == 'hub_scan':
            event_time = event_time + timedelta(hours=20)
        training_rows.append({
            'timestamp': event_time.isoformat(),
            'entity_type': 'parcel',
            'entity_id': parcel_id,
            'product_id': f'PARCEL_ENTITY_{parcel_id}',
            'sku': 'PARCEL_ENTITY',
            'parcel_id': parcel_id,
            'order_id': order_id,
            'event_type': event_name,
            'location': parcel_locations[min(position, len(parcel_locations) - 1)],
            'carrier': parcel_carrier,
            'route_code': parcel_route,
            'operator_id': random.choice(operators),
            'warehouse_id': warehouse_id,
            'quantity': item_count,
            'expected_quantity': item_count,
            'weight': parcel_weight,
            'expected_weight': parcel_expected_weight,
            'order_value': round(random.uniform(30, 1200), 2),
            'scan_confidence': round(random.uniform(0.7, 1.0), 2) if parcel_label == 'normal' else round(random.uniform(0.2, 0.85), 2),
            'customer_segment': customer_segment,
            'label': parcel_label,
        })

for order_number in range(61, 74):
    item_count = random.randint(1, 4)
    order_id = f'ORD-{order_number:04d}'
    parcel_id = f'PAR-{order_number:04d}'
    base_time = start_time + timedelta(hours=order_number * 3)
    carrier = random.choice(carriers)
    route_code = random.choice(routes)
    warehouse_id = random.choice(warehouses)
    customer_segment = random.choice(segments)
    anomaly_mode = random.choice(['clean', 'clean', 'quantity_gap', 'rare_route', 'delay'])
    for item_index in range(item_count):
        product_id = f'ITEM-{order_number:04d}-{item_index + 1}'
        sku = random.choice(skus)
        quantity = random.randint(1, 2)
        expected_quantity = quantity
        weight = round(random.uniform(0.2, 3.0), 2)
        expected_weight = weight
        event_sequence = list(normal_item_events)
        flow_locations = [warehouse_id, warehouse_id, 'HAMBURG_HUB', 'COLOGNE_HUB', 'DELIVERY_ZONE_A']
        flow_carrier = carrier
        flow_route = route_code
        if anomaly_mode == 'quantity_gap':
            expected_quantity = quantity + 1
        if anomaly_mode == 'rare_route':
            flow_route = 'R-RARE-77'
            flow_carrier = 'RARE_CARRIER'
            flow_locations = [warehouse_id, 'REMOTE_HUB', 'REMOTE_HUB', 'DELIVERY_ZONE_B', 'DELIVERY_ZONE_B']
        for position, event_name in enumerate(event_sequence):
            event_time = base_time + timedelta(minutes=position * 18)
            if anomaly_mode == 'delay' and event_name == 'in_transit':
                event_time = event_time + timedelta(hours=24)
            scoring_rows.append({
                'timestamp': event_time.isoformat(),
                'entity_type': 'item',
                'entity_id': product_id,
                'product_id': product_id,
                'sku': sku,
                'parcel_id': parcel_id,
                'order_id': order_id,
                'event_type': event_name,
                'location': flow_locations[min(position, len(flow_locations) - 1)],
                'carrier': flow_carrier,
                'route_code': flow_route,
                'operator_id': random.choice(operators),
                'warehouse_id': warehouse_id,
                'quantity': quantity,
                'expected_quantity': expected_quantity,
                'weight': weight,
                'expected_weight': expected_weight,
                'order_value': round(random.uniform(30, 1200), 2),
                'scan_confidence': round(random.uniform(0.3, 1.0), 2),
                'customer_segment': customer_segment,
            })
    for position, event_name in enumerate(normal_parcel_events):
        event_time = base_time + timedelta(minutes=position * 22)
        flow_route = route_code if anomaly_mode != 'rare_route' else 'R-RARE-77'
        flow_carrier = carrier if anomaly_mode != 'rare_route' else 'RARE_CARRIER'
        flow_locations = [warehouse_id, warehouse_id, 'HAMBURG_HUB', 'COLOGNE_HUB', 'DELIVERY_ZONE_A']
        if anomaly_mode == 'rare_route':
            flow_locations = [warehouse_id, 'REMOTE_HUB', 'REMOTE_HUB', 'DELIVERY_ZONE_B', 'DELIVERY_ZONE_B']
        if anomaly_mode == 'delay' and event_name == 'hub_scan':
            event_time = event_time + timedelta(hours=16)
        scoring_rows.append({
            'timestamp': event_time.isoformat(),
            'entity_type': 'parcel',
            'entity_id': parcel_id,
            'product_id': f'PARCEL_ENTITY_{parcel_id}',
            'sku': 'PARCEL_ENTITY',
            'parcel_id': parcel_id,
            'order_id': order_id,
            'event_type': event_name,
            'location': flow_locations[min(position, len(flow_locations) - 1)],
            'carrier': flow_carrier,
            'route_code': flow_route,
            'operator_id': random.choice(operators),
            'warehouse_id': warehouse_id,
            'quantity': item_count,
            'expected_quantity': item_count,
            'weight': round(random.uniform(1.0, 6.0), 2),
            'expected_weight': round(random.uniform(1.0, 6.0), 2),
            'order_value': round(random.uniform(30, 1200), 2),
            'scan_confidence': round(random.uniform(0.3, 1.0), 2),
            'customer_segment': customer_segment,
        })

training_path = base_dir / 'product_flow_training_sample.csv'
scoring_path = base_dir / 'product_flow_scoring_sample.csv'
pd.DataFrame(training_rows).to_csv(training_path, index=False)
pd.DataFrame(scoring_rows).to_csv(scoring_path, index=False)
print(f'[FlowGuard] Generated {training_path}')
print(f'[FlowGuard] Generated {scoring_path}')
