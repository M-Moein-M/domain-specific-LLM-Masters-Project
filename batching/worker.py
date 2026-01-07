import argparse
import asyncio
import sys
import json
import logging
from threading import TIMEOUT_MAX
from typing import List, Dict, Optional
import time

from aiofiles import open as aio_open
from datetime import timedelta
from inference import QnAGenInference, Inference, QnARefInference, QualityScoreInference, OpposeConvoInference, \
    StructuralQnAInference

import signal


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stderr)
    ]
)
logger = logging.getLogger(__name__)
MAX_REQUEST_ATTEMPTS = 30
REQUEST_TIMEOUT = 2*60
ON_THE_FLY_REQUESTS = 10
headers = {'content-type': 'application/json', 'Authorization': 'Bearer xFhGltj52Gn'}
WORKER_ID = None

class RequestQueue:
    successful_requests = 0
    failed_requests = 0
    completion_tokens_count = 0
    prompt_tokens_count = 0
    agent = None

    def __init__(self, max_concurrent_requests: int):
        """
        Initialize the request queue with a max number of concurrent requests.

        :param max_concurrent_requests: Maximum number of requests to process concurrently
        """
        self.max_concurrent_requests = max_concurrent_requests
        self.pending_queue = asyncio.Queue()
        self.active_requests = set()
        self.semaphore = asyncio.Semaphore(max_concurrent_requests)
        assert RequestQueue.agent is not None

    async def add_request(self, data: Dict):
        """
        Add a request to the queue.

        :param data: Request data to be processed
        """
        id = data['id']
        data['attempt'] += 1  # keep track of attempt
        if data['attempt'] <= MAX_REQUEST_ATTEMPTS:
            logger.warning(f"Timeout for request id: {id}. Requeueing attempt {data['attempt']}.")
            await self.pending_queue.put(data)
            await self.process_queue()
        else:
            RequestQueue.failed_requests += 1
            logger.error(f"Max retries reached. Dropping the request: id: {id}.")


    async def process_queue(self):
        """
        Process the queue by sending requests up to the max concurrent limit.
        """
        while (not self.pending_queue.empty() and
               len(self.active_requests) < self.max_concurrent_requests):
            try:
                # Get a request from the queue without blocking
                data = self.pending_queue.get_nowait()

                # Create a task for the request
                task = asyncio.create_task(self.send_request(data))
                self.active_requests.add(task)

                # Remove the request from active set when it's done
                task.add_done_callback(self.active_requests.discard)
            except asyncio.QueueEmpty:
                break

    async def send_request(self, data: Dict):
        """
        Send a single request with error handling and retry mechanism.

        :param data: Request data to process
        :return: Processed request result
        """
        try:
            async with self.semaphore:
                id = data['id']
                try:
                    logger.info(f"Sending request for id: {id}")
                    req_body = self.agent.get_body(data=data)

                    # Implement retry mechanism with timeout
                    try:
                        completion = await asyncio.wait_for(
                            self.agent.client.chat.completions.create(**req_body),
                            timeout=TIMEOUT_MAX
                        )

                        content = self.agent.parse(completion, data=data, id=id)
                        assert content.get('id') is not None

                        # Write to output file
                        async with aio_open(output_file, mode='a', encoding='utf-8') as fout:
                            await fout.write(json.dumps(content) + '\n')

                        logger.info(f"Successfully processed request for id: {id}")
                        RequestQueue.update_statistics(completion)

                        return content

                    except asyncio.TimeoutError:
                        logger.warning(f"Timeout for request id: {id}. Requeueing.")
                        await self.add_request(data)
                except json.decoder.JSONDecodeError as e:
                    logger.error(f"Error decoding JSON: {e}\n id:{id} content for JSON error: <<\n{completion.choices[0].message.content}\n>>\n{20*'--'}")
                except Exception as e:
                    logger.error(f"Error processing request for id:{id} url: {self.agent.url}: {e}")
                    # Requeue the failed request
                    await self.add_request(data)

        except Exception as final_error:
            logger.critical(f"Unhandled error in send_request: {final_error}")

    @staticmethod
    def update_statistics(completion):
        RequestQueue.successful_requests += 1
        RequestQueue.completion_tokens_count += completion.usage.completion_tokens
        RequestQueue.prompt_tokens_count += completion.usage.prompt_tokens


async def parse_file(file_path: str, request_queue: RequestQueue):
    """
    Parse the file asynchronously and add each line of data to the request queue.

    :param file_path: Path to the input file
    :param request_queue: Queue to add parsed data
    """
    try:
        logger.info(f"Start parsing: {file_path}")
        async with aio_open(file_path, mode='r', encoding='utf-8', buffering=4_194_304) as file:
            async for line in file:
                # filter some of the chunks if needed
                try:
                    chunk = json.loads(line.strip())
                    if RequestQueue.agent.pass_filters(chunk):
                        assert chunk.get('attempt') is None  # avoid overwriting a chunk field
                        chunk['attempt'] = 0
                        await request_queue.add_request(chunk)
                except json.JSONDecodeError as e:
                    logger.error(f"Error decoding JSON from line in {file_path}: {e}")

        logger.info(f"Finished parsing: {file_path}")
    except Exception as e:
        logger.error(f"Error while parsing {file_path}: {e}")


def load_worker_configs():
    assert WORKER_ID is not None
    try:
        with open("worker_config.json", "r") as f:
            config = json.load(f)
        if config.get(WORKER_ID):
            RequestQueue.agent.update_client(config.get(WORKER_ID))
            logger.info(f"Config reloaded: {config}")
        else:
            logger.error(f"No config specified for {WORKER_ID}")
    except FileNotFoundError:
        logger.error("Config file not found.")

def handle_usr_signal(signum, frame):
    logger.info("Received SIGUSR1. Reloading configuration...")
    load_worker_configs()

try:
    # Attach the signal handler to SIGUSR1
    signal.signal(signal.SIGUSR1, handle_usr_signal)
except AttributeError as e:
    # if it is not supported in windows
    logger.error(e)



async def main(input_files: str, output_path: str, max_concurrent: int = ON_THE_FLY_REQUESTS):
    """
    Main function to coordinate file parsing and sending HTTP requests.

    :param agent: object of Inference class to handle api calls and parsing
    :param input_files: Comma-separated list of input files
    :param output_path: Path to output file
    :param max_concurrent: Maximum number of concurrent requests
    """
    global output_file
    output_file = output_path

    # Create request queue with max concurrent requests

    request_queue = RequestQueue(max_concurrent)

    # Split input files
    input_list = input_files.split(',')

    # Create parsing tasks for all input files
    parse_tasks = [parse_file(file_path, request_queue) for file_path in input_list]

    # Wait for all parsing and processing to complete
    await asyncio.gather(*parse_tasks)

    # Wait for any remaining requests to complete
    while not request_queue.pending_queue.empty() or request_queue.active_requests:
        await asyncio.sleep(1)
        await request_queue.process_queue()


if __name__ == "__main__":
    start_time = time.time()

    parser = argparse.ArgumentParser(description="Asynchronous file parser and HTTP sender")
    parser.add_argument(
        "--input-files", type=str, required=True,
        help="Comma-separated list of input files. i.e. --input-files file1,file2"
    )
    parser.add_argument(
        "--output-file", type=str, required=True,
        help="single output file that merges the results. i.e --output-file output1"
    )

    parser.add_argument(
        "--worker-id", type=str, required=True,
        help="worker id - used for reloading agent configs"
    )

    parser.add_argument(
        "--endpoint", type=str, required=True,
        help="ip address of the AI assistant"
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=ON_THE_FLY_REQUESTS,
        help=f"Maximum number of concurrent requests (default: {ON_THE_FLY_REQUESTS})"
    )

    parser.add_argument(
        "--agent", type=str, default="generate",
        help="type of inference agent to use: ""generate"" for generating QnA pairs, ""refine"" for refining QnA pairs, ""quality"" for quality labeling"
    )

    parser.add_argument(
        "--model", type=str, required=True,
        help="model name to use on the endpoint"
    )

    args = parser.parse_args()


    logger.info(f"Base URL: {args.endpoint}")
    logger.info(f"Max Concurrent Requests: {args.max_concurrent}")

    # Run the asyncio program
    agent_type = args.agent
    model = args.model
    WORKER_ID = args.worker_id
    if agent_type == "generate":
        RequestQueue.agent = QnAGenInference(args.endpoint, model)
    elif agent_type == "refine":
        RequestQueue.agent = QnARefInference(args.endpoint, model)
    elif agent_type == "quality":
        RequestQueue.agent = QualityScoreInference(args.endpoint, model)
    elif agent_type == "oppose":
        RequestQueue.agent = OpposeConvoInference(args.endpoint, model)
    elif agent_type == "structural":
        RequestQueue.agent = StructuralQnAInference(args.endpoint, model)

    assert RequestQueue.agent is not None
    asyncio.run(main(args.input_files, args.output_file, args.max_concurrent))

    total = max(RequestQueue.successful_requests+RequestQueue.failed_requests, 1)

    total_time = time.time() - start_time  # seconds
    print(f"Total chunks: {total}, Success rate: {100*RequestQueue.successful_requests/total:.2f}% "
          f"Total token rate: {(RequestQueue.prompt_tokens_count+RequestQueue.completion_tokens_count)/total_time:.2f}/s "
          f"Prompt token rate: {RequestQueue.prompt_tokens_count/total_time:.2f}/s "
          f"Completion token rate: {RequestQueue.completion_tokens_count/total_time:.2f}/s "
          f"Total runtime: {timedelta(seconds=int(total_time))}")
