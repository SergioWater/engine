# logic.py

from typing import Dict, Any, Optional
from database import SpatialDatabase, get_database
from nlp_engine import NLPEngine, ZoningMetrics

class ArbitrageEngine:
    def __init__(self, db_path: str = "zoning_arbitrage.duckdb"):
        self.db = get_database(db_path)
        self.nlp = NLPEngine()
        # We use a cache to prevent redundant LLM calls for the same zoning code.
        self._zoning_cache: Dict[str, ZoningMetrics] = {}

    def get_zoning_metrics(self, zoning_code: str) -> Optional[ZoningMetrics]:
        if not zoning_code or zoning_code == "NULL":
            return None
        
        if zoning_code in self._zoning_cache:
            return self._zoning_cache[zoning_code]
            
        metrics = self.nlp.extract_zoning_metrics(zoning_code)
        
        if metrics:
            self._zoning_cache[zoning_code] = metrics
            
        return metrics

    def calculate_spread(self, apn: str) -> Optional[Dict[str, Any]]:
        parcel = self.db.get_parcel_by_apn(apn)
        
        if not parcel:
            return None
            
        metrics = self.get_zoning_metrics(parcel["base_zoning"])
        
        if not metrics:
            return None
            
        lot_acres = parcel["lot_sqft"] / 43560.0 if parcel["lot_sqft"] else 0.0
        base_units = int(lot_acres * metrics.base_density_per_acre)
        
        # We calculate AB 2345 and AB 1287 stacked bonuses for maximum yield.
        if metrics.allows_ab_2345 and base_units >= 5:
            leveraged_units = int(base_units * 1.50)
            # AB 1287 allows stacking up to another 50 percent if specific affordability tiers are met.
            max_stacked_units = int(base_units * 2.00) 
        else:
            leveraged_units = base_units
            max_stacked_units = base_units
            
        arbitrage_delta = max_stacked_units - base_units
        
        return {
            "apn": apn,
            "absentee_owner": parcel["is_absentee"],
            "base_units_allowed": base_units,
            "leveraged_units_allowed": leveraged_units,
            "max_stacked_units": max_stacked_units,
            "unit_arbitrage_spread": arbitrage_delta,
            "target_score": self._score_target(arbitrage_delta, parcel["is_absentee"])
        }
        
    def _score_target(self, spread: int, is_absentee: bool) -> int:
        score = 0
        
        if spread > 10:
            score += 50
        elif spread > 0:
            score += 25
            
        if is_absentee:
            score += 50
            
        return score

    def scan_county(self, limit: int = 100) -> list:
        results = []
        columns, rows = self.db.list_parcels_for_grid(limit=limit)
        
        for row in rows:
            apn = row[0]
            spread_data = self.calculate_spread(apn)
            
            if spread_data and spread_data["target_score"] >= 75:
                results.append(spread_data)
                
        return sorted(results, key=lambda x: x["target_score"], reverse=True)
