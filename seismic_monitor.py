"""
Geo seismic data monitoring module.
Monitors data ingestion, processing, and storage with logs and metrics.
"""
import time
import logging
import random
from typing import Dict, List, Optional
from opentelemetry import metrics, trace
from opentelemetry.metrics import get_meter
from data_params import get_params, get_range

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
meter = get_meter(__name__)

# Create metrics
data_ingestion_rate = meter.create_histogram(
    name="seismic.data.ingestion.rate.bytes_per_second",
    description="Seismic data ingestion rate",
    unit="By/s",
)

data_processing_latency = meter.create_histogram(
    name="seismic.data.processing.latency.seconds",
    description="Latency for processing seismic data chunks",
    unit="s",
)

data_storage_size = meter.create_up_down_counter(
    name="seismic.data.storage.size.bytes",
    description="Total size of stored seismic data",
    unit="By",
)

data_chunks_processed = meter.create_up_down_counter(
    name="seismic.data.chunks.processed.count",
    description="Number of data chunks processed",
    unit="1",
)

data_quality_score = meter.create_histogram(
    name="seismic.data.quality.score",
    description="Quality score of seismic data (0-100)",
    unit="1",
)

class SeismicDataProcessor:
    """Processes geo seismic data with monitoring."""
    
    def __init__(self, params: Optional[Dict] = None):
        self.total_stored = 0
        self.chunks_processed = 0
        self.params = params or get_params()
    
    def ingest_data(self, source: str, data_size: int, data_type: str = "seismic") -> Dict:
        """Ingest seismic data with monitoring."""
        logger.info(f"Ingesting {data_size} bytes of {data_type} data from {source}")
        
        start_time = time.time()
        
        with tracer.start_as_current_span(
            "seismic.data.ingestion",
            attributes={
                "data.source": source,
                "data.type": data_type,
                "data.size": data_size,
            }
        ) as span:
            # Simulate data ingestion
            ing_min, ing_max = get_range(
                self.params, ["seismic", "ingestion_seconds"], 0.5, 2.0
            )
            ingestion_time = random.uniform(ing_min, ing_max)
            time.sleep(ingestion_time)
            
            rate = data_size / ingestion_time
            
            # Record metrics
            attributes = {
                "data.source": source,
                "data.type": data_type,
            }
            data_ingestion_rate.record(rate, attributes=attributes)
            
            span.set_attribute("ingestion.rate", rate)
            span.set_attribute("ingestion.duration", ingestion_time)
            
            logger.info(f"Data ingested at {rate/1024/1024:.2f} MB/s")
            
            return {
                "source": source,
                "size": data_size,
                "type": data_type,
                "ingestion_rate": rate,
                "duration": ingestion_time,
            }
    
    def process_chunk(self, chunk_id: str, chunk_size: int, chunk_type: str = "seismic") -> Dict:
        """Process a chunk of seismic data."""
        logger.info(f"Processing chunk {chunk_id} ({chunk_size} bytes)")
        
        start_time = time.time()
        
        with tracer.start_as_current_span(
            "seismic.data.processing",
            attributes={
                "chunk.id": chunk_id,
                "chunk.type": chunk_type,
                "chunk.size": chunk_size,
            }
        ) as span:
            # Simulate processing steps
            with tracer.start_as_current_span("seismic.data.validation") as sub_span:
                validation = self.params.get("seismic", {}).get("validation_seconds", 0.1)
                time.sleep(validation)
                quality_min, quality_max = get_range(
                    self.params, ["seismic", "quality_score"], 85, 99
                )
                quality_score = random.uniform(quality_min, quality_max)
                sub_span.set_attribute("quality.score", quality_score)
                data_quality_score.record(quality_score, attributes={"chunk.type": chunk_type})
            
            with tracer.start_as_current_span("seismic.data.transform") as sub_span:
                transform_min, transform_max = get_range(
                    self.params, ["seismic", "transform_seconds"], 0.2, 0.8
                )
                time.sleep(random.uniform(transform_min, transform_max))
                sub_span.set_attribute("transform.type", "fourier")
            
            with tracer.start_as_current_span("seismic.data.analysis") as sub_span:
                analysis_min, analysis_max = get_range(
                    self.params, ["seismic", "analysis_seconds"], 0.3, 1.0
                )
                time.sleep(random.uniform(analysis_min, analysis_max))
                sub_span.set_attribute("analysis.type", "pattern_detection")
                patterns_min, patterns_max = get_range(
                    self.params, ["seismic", "patterns_found"], 5, 20
                )
                sub_span.set_attribute("patterns.found", random.randint(int(patterns_min), int(patterns_max)))
            
            processing_time = time.time() - start_time
            
            # Record metrics
            attributes = {
                "chunk.type": chunk_type,
            }
            data_processing_latency.record(processing_time, attributes=attributes)
            data_chunks_processed.add(1, attributes=attributes)
            
            span.set_attribute("processing.duration", processing_time)
            span.set_attribute("quality.score", quality_score)
            
            self.chunks_processed += 1
            
            logger.info(f"Chunk {chunk_id} processed in {processing_time:.2f}s (quality: {quality_score:.1f})")
            
            return {
                "chunk_id": chunk_id,
                "processing_time": processing_time,
                "quality_score": quality_score,
                "output_size": int(chunk_size * 0.9),
            }
    
    def store_data(self, data_id: str, data_size: int, location: str = "elasticsearch") -> Dict:
        """Store processed seismic data."""
        logger.info(f"Storing data {data_id} ({data_size} bytes) to {location}")
        
        with tracer.start_as_current_span(
            "seismic.data.storage",
            attributes={
                "data.id": data_id,
                "storage.location": location,
                "data.size": data_size,
            }
        ) as span:
            # Simulate storage
            storage_min, storage_max = get_range(
                self.params, ["seismic", "storage_seconds"], 0.1, 0.5
            )
            storage_time = random.uniform(storage_min, storage_max)
            time.sleep(storage_time)
            
            self.total_stored += data_size
            
            # Record metrics
            data_storage_size.add(data_size, attributes={"storage.location": location})
            
            span.set_attribute("storage.duration", storage_time)
            span.set_attribute("total.stored", self.total_stored)
            
            logger.info(f"Data {data_id} stored successfully")
            
            return {
                "data_id": data_id,
                "size": data_size,
                "location": location,
                "storage_time": storage_time,
                "total_stored": self.total_stored,
            }
    
    def process_pipeline(self, source: str, data_size: int, num_chunks: int = 10) -> Dict:
        """Run a complete data processing pipeline."""
        logger.info(f"Starting pipeline: {source} -> {num_chunks} chunks")
        
        with tracer.start_as_current_span(
            "seismic.data.pipeline",
            attributes={
                "pipeline.source": source,
                "pipeline.data.size": data_size,
                "pipeline.chunks": num_chunks,
            }
        ) as span:
            # Ingest
            ingestion_result = self.ingest_data(source, data_size)
            
            # Process chunks
            chunk_size = data_size // num_chunks
            processed_chunks = []
            
            for i in range(num_chunks):
                chunk_id = f"{source}_chunk_{i}"
                chunk_result = self.process_chunk(chunk_id, chunk_size)
                processed_chunks.append(chunk_result)
            
            # Store results
            stored_data = []
            for chunk_result in processed_chunks:
                data_id = f"stored_{chunk_result['chunk_id']}"
                store_result = self.store_data(data_id, chunk_result['output_size'])
                stored_data.append(store_result)
            
            total_processing_time = sum(c['processing_time'] for c in processed_chunks)
            avg_quality = sum(c['quality_score'] for c in processed_chunks) / len(processed_chunks)
            
            span.set_attribute("pipeline.total.time", total_processing_time)
            span.set_attribute("pipeline.avg.quality", avg_quality)
            span.set_attribute("pipeline.chunks.processed", len(processed_chunks))
            
            logger.info(f"Pipeline completed: {len(processed_chunks)} chunks, avg quality: {avg_quality:.1f}")
            
            return {
                "source": source,
                "chunks_processed": len(processed_chunks),
                "total_processing_time": total_processing_time,
                "avg_quality": avg_quality,
                "total_stored": self.total_stored,
            }
