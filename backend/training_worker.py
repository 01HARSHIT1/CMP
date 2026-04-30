from rq import SimpleWorker

from app.config import settings
from app.services.queue_service import get_redis_connection


if __name__ == "__main__":
    redis_conn = get_redis_connection()
    # Windows-safe worker: SimpleWorker avoids os.fork().
    worker = SimpleWorker([settings.training_queue_name], connection=redis_conn)
    worker.work()
