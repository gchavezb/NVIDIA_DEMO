"""
AI/Analysis job monitoring module.
Creates traces and metrics for seismic analysis jobs.
"""
import time
import logging
import random
from typing import Dict, Optional
from opentelemetry import trace, metrics
from opentelemetry.trace import Status, StatusCode
from opentelemetry.metrics import get_meter
from data_params import get_params, get_range

logger = logging.getLogger(__name__)

tracer = trace.get_tracer(__name__)
meter = get_meter(__name__)

# Create metrics
job_duration = meter.create_histogram(
    name="seismic.job.duration.seconds",
    description="Duration of seismic analysis jobs in seconds",
    unit="s",
)

job_queue_size = meter.create_up_down_counter(
    name="seismic.job.queue.size",
    description="Number of jobs in the queue",
    unit="1",
)

job_success_count = meter.create_up_down_counter(
    name="seismic.job.success.count",
    description="Number of successful jobs",
    unit="1",
)

job_failure_count = meter.create_up_down_counter(
    name="seismic.job.failure.count",
    description="Number of failed jobs",
    unit="1",
)

job_data_processed = meter.create_up_down_counter(
    name="seismic.job.data.processed.bytes",
    description="Amount of seismic data processed in bytes",
    unit="By",
)

class SeismicAnalysisJob:
    """Represents a seismic analysis job."""
    
    def __init__(self, job_id: str, data_size: int, job_type: str = "inference", params: Optional[Dict] = None):
        self.job_id = job_id
        self.data_size = data_size
        self.job_type = job_type
        self.start_time = None
        self.end_time = None
        self.status = "pending"
        self.params = params or get_params()
    
    def execute(self) -> Dict:
        """Execute the analysis job with tracing."""
        with tracer.start_as_current_span(
            f"seismic.analysis.{self.job_type}",
            attributes={
                "job.id": self.job_id,
                "job.type": self.job_type,
                "job.data.size": self.data_size,
            }
        ) as span:
            self.start_time = time.time()
            self.status = "running"
            
            try:
                # Simulate different job types
                if self.job_type == "inference":
                    result = self._run_inference()
                elif self.job_type == "training":
                    result = self._run_training()
                elif self.job_type == "preprocessing":
                    result = self._run_preprocessing()
                else:
                    result = self._run_generic()
                
                self.end_time = time.time()
                duration = self.end_time - self.start_time
                
                # Record metrics
                attributes = {
                    "job.type": self.job_type,
                    "job.status": "success",
                }
                job_duration.record(duration, attributes=attributes)
                job_success_count.add(1, attributes=attributes)
                job_data_processed.add(self.data_size, attributes=attributes)
                
                span.set_status(Status(StatusCode.OK))
                span.set_attribute("job.duration", duration)
                span.set_attribute("job.status", "success")
                span.set_attribute("job.result.size", result.get("output_size", 0))
                
                self.status = "completed"
                logger.info(f"Job {self.job_id} completed successfully in {duration:.2f}s")
                
                return {
                    "job_id": self.job_id,
                    "status": "success",
                    "duration": duration,
                    "result": result,
                }
                
            except Exception as e:
                self.end_time = time.time()
                duration = self.end_time - self.start_time
                
                # Record failure metrics
                attributes = {
                    "job.type": self.job_type,
                    "job.status": "failure",
                }
                job_duration.record(duration, attributes=attributes)
                job_failure_count.add(1, attributes=attributes)
                
                span.set_status(Status(StatusCode.ERROR, str(e)))
                span.set_attribute("job.duration", duration)
                span.set_attribute("job.status", "failure")
                span.set_attribute("error.message", str(e))
                
                self.status = "failed"
                logger.error(f"Job {self.job_id} failed: {e}")
                
                return {
                    "job_id": self.job_id,
                    "status": "failure",
                    "duration": duration,
                    "error": str(e),
                }
    
    def _run_inference(self) -> Dict:
        """Run inference job."""
        model_load = self.params.get("jobs", {}).get("inference", {}).get("model_load_seconds", 0.1)
        with tracer.start_as_current_span("seismic.inference.model_load") as span:
            time.sleep(model_load)  # Simulate model loading
            span.set_attribute("model.size.mb", 500)
        
        with tracer.start_as_current_span("seismic.inference.data_load") as span:
            data_load = self.params.get("jobs", {}).get("inference", {}).get("data_load_seconds", 0.2)
            time.sleep(data_load)  # Simulate data loading
            span.set_attribute("data.size.mb", self.data_size / (1024 * 1024))
        
        with tracer.start_as_current_span("seismic.inference.compute") as span:
            # Simulate GPU computation
            compute_min, compute_max = get_range(
                self.params, ["jobs", "inference", "compute_seconds"], 1.0, 5.0
            )
            compute_time = random.uniform(compute_min, compute_max)
            time.sleep(compute_time)
            span.set_attribute("compute.time", compute_time)
            util_min, util_max = get_range(
                self.params, ["jobs", "inference", "gpu_utilization"], 80, 95
            )
            span.set_attribute("gpu.utilization", random.uniform(util_min, util_max))
        
        with tracer.start_as_current_span("seismic.inference.postprocess") as span:
            postprocess = self.params.get("jobs", {}).get("inference", {}).get("postprocess_seconds", 0.1)
            time.sleep(postprocess)  # Simulate post-processing
            output_size = int(self.data_size * 0.8)
            span.set_attribute("output.size.mb", output_size / (1024 * 1024))
        
        return {
            "output_size": output_size,
            "predictions": random.randint(100, 1000),
        }
    
    def _run_training(self) -> Dict:
        """Run training job."""
        setup = self.params.get("jobs", {}).get("training", {}).get("setup_seconds", 0.2)
        epochs = int(self.params.get("jobs", {}).get("training", {}).get("epochs", 10))
        with tracer.start_as_current_span("seismic.training.setup") as span:
            time.sleep(setup)
            span.set_attribute("epochs", epochs)
            span.set_attribute("batch.size", 32)
        
        for epoch in range(epochs):
            with tracer.start_as_current_span("seismic.training.epoch") as span:
                span.set_attribute("epoch.number", epoch)
                epoch_min, epoch_max = get_range(
                    self.params, ["jobs", "training", "epoch_seconds"], 0.5, 1.5
                )
                time.sleep(random.uniform(epoch_min, epoch_max))
                loss_min, loss_max = get_range(self.params, ["jobs", "training", "loss"], 0.1, 0.5)
                acc_min, acc_max = get_range(self.params, ["jobs", "training", "accuracy"], 0.85, 0.99)
                span.set_attribute("loss", random.uniform(loss_min, loss_max))
                span.set_attribute("accuracy", random.uniform(acc_min, acc_max))
        
        return {
            "output_size": self.data_size,
            "final_loss": random.uniform(*get_range(self.params, ["jobs", "training", "final_loss"], 0.05, 0.2)),
            "final_accuracy": random.uniform(
                *get_range(self.params, ["jobs", "training", "final_accuracy"], 0.90, 0.99)
            ),
        }
    
    def _run_preprocessing(self) -> Dict:
        """Run preprocessing job."""
        with tracer.start_as_current_span("seismic.preprocessing.normalize") as span:
            normalize = self.params.get("jobs", {}).get("preprocessing", {}).get("normalize_seconds", 0.3)
            time.sleep(normalize)
        
        with tracer.start_as_current_span("seismic.preprocessing.filter") as span:
            filter_time = self.params.get("jobs", {}).get("preprocessing", {}).get("filter_seconds", 0.2)
            time.sleep(filter_time)
            span.set_attribute("filter.type", "bandpass")
        
        with tracer.start_as_current_span("seismic.preprocessing.transform") as span:
            transform = self.params.get("jobs", {}).get("preprocessing", {}).get("transform_seconds", 0.4)
            time.sleep(transform)
            span.set_attribute("transform.type", "fft")
        
        samples_min, samples_max = get_range(
            self.params, ["jobs", "preprocessing", "processed_samples"], 10000, 100000
        )
        return {
            "output_size": int(self.data_size * 1.1),
            "processed_samples": random.randint(int(samples_min), int(samples_max)),
        }
    
    def _run_generic(self) -> Dict:
        """Run generic analysis job."""
        gen_min, gen_max = get_range(self.params, ["jobs", "generic", "duration_seconds"], 0.5, 2.0)
        time.sleep(random.uniform(gen_min, gen_max))
        return {
            "output_size": self.data_size,
            "processed": True,
        }

class JobQueue:
    """Manages a queue of analysis jobs."""
    
    def __init__(self, params: Optional[Dict] = None):
        self.queue = []
        self.running_jobs = []
        self.completed_jobs = []
        self.params = params or get_params()
    
    def add_job(self, job: SeismicAnalysisJob):
        """Add a job to the queue."""
        self.queue.append(job)
        job_queue_size.add(1, attributes={"queue.status": "pending"})
        logger.info(f"Added job {job.job_id} to queue")
    
    def process_job(self) -> Optional[Dict]:
        """Process the next job in the queue."""
        if not self.queue:
            return None
        
        job = self.queue.pop(0)
        job_queue_size.add(-1, attributes={"queue.status": "pending"})
        job_queue_size.add(1, attributes={"queue.status": "running"})
        
        self.running_jobs.append(job)
        result = job.execute()
        
        self.running_jobs.remove(job)
        self.completed_jobs.append(job)
        job_queue_size.add(-1, attributes={"queue.status": "running"})
        
        return result
