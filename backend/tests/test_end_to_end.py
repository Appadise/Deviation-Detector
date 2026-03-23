from __future__ import annotations

from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from app.main import app


class FlowGuardEndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.samples_dir = Path(__file__).resolve().parents[1] / 'app' / 'samples'

    def test_training_scoring_and_record_scoring(self) -> None:
        training_path = self.samples_dir / 'product_flow_training_sample.csv'
        scoring_path = self.samples_dir / 'product_flow_scoring_sample.csv'
        with training_path.open('rb') as handle:
            response = self.client.post(
                '/api/v1/train',
                files={'file': ('product_flow_training_sample.csv', handle, 'text/csv')},
                data={'contamination': '0.05'},
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['message'], 'Training completed successfully')
        self.assertTrue(payload['metadata']['model_ready'])
        self.assertGreater(len(payload['preview']), 0)
        with scoring_path.open('rb') as handle:
            response = self.client.post(
                '/api/v1/score',
                files={'file': ('product_flow_scoring_sample.csv', handle, 'text/csv')},
            )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload['message'], 'Scoring completed successfully')
        self.assertIn('download_url', payload)
        self.assertGreater(payload['rows_scored'], 0)
        record_response = self.client.post(
            '/api/v1/score-record',
            json={
                'record': {
                    'timestamp': '2026-03-14T10:25:00Z',
                    'entity_type': 'item',
                    'entity_id': 'ITEM-9001-1',
                    'product_id': 'ITEM-9001-1',
                    'sku': 'SKU-LAPTOP',
                    'parcel_id': 'PAR-9001',
                    'order_id': 'ORD-9001',
                    'event_type': 'packed',
                    'location': 'BERLIN_SORT',
                    'carrier': 'DHL',
                    'route_code': 'R-DE-01',
                    'operator_id': 'OP-100',
                    'warehouse_id': 'WH-01',
                    'quantity': 1,
                    'expected_quantity': 1,
                    'weight': 1.7,
                    'expected_weight': 1.7,
                    'order_value': 980,
                    'scan_confidence': 0.97,
                    'customer_segment': 'enterprise',
                }
            },
        )
        self.assertEqual(record_response.status_code, 200)
        record_payload = record_response.json()
        self.assertEqual(record_payload['message'], 'Scoring completed successfully')
        self.assertIn('risk_score', record_payload['record'])


if __name__ == '__main__':
    unittest.main()
