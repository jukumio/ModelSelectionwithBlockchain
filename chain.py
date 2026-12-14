"""Local Ethereum deployment and read/write access for evaluation receipts."""
from __future__ import annotations

from urllib.parse import urlsplit

from web3 import Web3
from web3.exceptions import ContractLogicError

from .evidence import HERE, read_json, save_json


ZERO = bytes(32)


def bytes_id(text):
    buffer = text.encode("ascii")
    if not 1 <= len(buffer) <= 32:
        raise ValueError("Experiment and sensor identifiers must fit in 32 ASCII bytes")
    return buffer.ljust(32, b"\0")


def artifact(name):
    path = HERE / "out" / f"{name}.sol" / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Build the contracts with Foundry first.")
    return read_json(path)


class Ledger:
    def __init__(self, rpc_url):
        url = urlsplit(rpc_url)
        if (url.scheme, url.hostname, url.username, url.password) not in (
            ("http", "127.0.0.1", None, None), ("http", "localhost", None, None),
            ("http", "::1", None, None)
        ):
            raise ValueError("This demo connects to a loopback HTTP Anvil endpoint")
        self.web3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 30}))
        if not self.web3.client_version.lower().startswith("anvil/"):
            raise ValueError("Use a local Anvil development chain")
        self.identity = {
            "chain_id": self.web3.eth.chain_id,
            "genesis_hash": self.web3.to_hex(self.web3.eth.get_block(0)["hash"]),
        }

    def local_account(self, index):
        accounts = self.web3.eth.accounts
        if index >= len(accounts):
            raise ValueError("Anvil needs separate unlocked evaluator and reviewer accounts")
        return accounts[index]

    def send(self, function):
        tx = function.transact({"from": self.evaluator})
        receipt = self.web3.eth.wait_for_transaction_receipt(tx, timeout=120)
        if receipt["status"] != 1:
            raise ValueError(f"Transaction reverted: {self.web3.to_hex(tx)}")
        return receipt

    def contract(self, name, address=None):
        code = artifact(name)
        if address is None:
            return self.web3.eth.contract(abi=code["abi"], bytecode=code["bytecode"]["object"])
        return self.web3.eth.contract(address=address, abi=code["abi"])

    def deploy(self, path):
        if path.exists():
            return self.connect(path)
        self.evaluator = self.local_account(0)
        reviewer = self.local_account(1)
        selection = self.send(self.contract("SelectionRegistry").constructor())
        test = self.send(self.contract("TestRegistry").constructor(selection["contractAddress"]))
        config = {**self.identity, "evaluator": self.evaluator, "reviewer": reviewer,
                  "deployments": {}}
        for name, receipt in (("SelectionRegistry", selection), ("TestRegistry", test)):
            address = receipt["contractAddress"]
            record = self.describe_receipt(receipt)
            record["address"] = address
            record["code_hash"] = self.code_hash(address)
            config["deployments"][name] = record
        save_json(path, config)
        return config

    def code_hash(self, address):
        code = self.web3.eth.get_code(address)
        if not code:
            raise ValueError("Contract code is missing. Check the Anvil state and deployment file.")
        return self.web3.to_hex(self.web3.keccak(code))

    def connect(self, path):
        config = read_json(path)
        if any(config[key] != value for key, value in self.identity.items()):
            raise ValueError(
                f"Ledger at {path} belongs to chain {config['chain_id']} "
                f"(genesis {config['genesis_hash']}). The current Anvil is chain "
                f"{self.identity['chain_id']} (genesis {self.identity['genesis_hash']}). "
                "Use the same unused --output-dir for deploy and showcase on the current chain, "
                "or reconnect to the original Anvil state to review its transactions."
            )
        self.evaluator, self.reviewer = config["evaluator"], config["reviewer"]
        if self.evaluator == self.reviewer:
            raise ValueError("Use separate evaluator and reviewer addresses")
        self.deployments = config["deployments"]
        for name, record in self.deployments.items():
            receipt = self.web3.eth.get_transaction_receipt(record["transaction"])
            if (receipt["contractAddress"] != record["address"]
                    or self.describe_receipt(receipt) != {
                        key: value for key, value in record.items() if key not in ("address", "code_hash")
                    }
                    or self.code_hash(record["address"]) != record["code_hash"]):
                raise ValueError(f"{name} differs from its deployment receipt")
        self.selection = self.contract("SelectionRegistry", self.deployments["SelectionRegistry"]["address"])
        self.test = self.contract("TestRegistry", self.deployments["TestRegistry"]["address"])
        if (self.selection.functions.evaluator().call() != self.evaluator
                or self.test.functions.evaluator().call() != self.evaluator
                or self.test.functions.selectionRegistry().call() != self.selection.address):
            raise ValueError("The registries do not share the expected authority and contract link")
        return config

    def describe_receipt(self, receipt):
        price = receipt["effectiveGasPrice"]
        gas = receipt["gasUsed"]
        return {"transaction": self.web3.to_hex(receipt["transactionHash"]),
                "block_hash": self.web3.to_hex(receipt["blockHash"]),
                "block": receipt["blockNumber"], "transaction_index": receipt["transactionIndex"],
                "gas_used": gas, "effective_gas_price_wei": price, "fee_wei": gas * price}

    def event_receipt(self, name, event, key):
        events = event.get_logs(from_block=self.deployments[name]["block"],
                                to_block="latest", argument_filters={"key": key})
        if len(events) != 1:
            raise ValueError(f"Expected exactly one {name} event for this experiment/site")
        receipt = self.web3.eth.get_transaction_receipt(events[0]["transactionHash"])
        if receipt["status"] != 1 or receipt["from"] != self.evaluator:
            raise ValueError(f"{name} event has an invalid receipt")
        return self.describe_receipt(receipt)

    def key(self, experiment, sensor):
        return self.selection.functions.selectionKey(bytes_id(experiment), bytes_id(sensor)).call()

    def read_selection(self, key):
        experiment, sensor, rule, model, report, evaluator = self.selection.functions.selections(key).call(
            {"from": self.reviewer})
        if model == ZERO:
            return None
        if evaluator != self.evaluator:
            raise ValueError("Unexpected selection evaluator")
        return {"experiment": experiment.rstrip(b"\0").decode("ascii"),
                "sensor": sensor.rstrip(b"\0").decode("ascii"),
                "rule_sha256": rule.hex(), "model_version": model.hex(), "report_sha256": report.hex(),
                "evaluator": evaluator,
                "receipt": self.event_receipt("SelectionRegistry", self.selection.events.SelectionRegistered(), key)}

    def read_test(self, key):
        model, report, evaluator = self.test.functions.tests(key).call({"from": self.reviewer})
        if model == ZERO:
            return None
        if evaluator != self.evaluator:
            raise ValueError("Unexpected test evaluator")
        return {"model_version": model.hex(), "report_sha256": report.hex(), "evaluator": evaluator,
                "receipt": self.event_receipt("TestRegistry", self.test.events.TestRegistered(), key)}

    def write_selection(self, experiment, sensor, rules_hash, version, digest):
        return self.send(self.selection.functions.registerSelection(
            bytes_id(experiment), bytes_id(sensor), bytes.fromhex(rules_hash),
            bytes.fromhex(version), bytes.fromhex(digest)))

    def write_test(self, key, version, digest):
        return self.send(self.test.functions.registerTest(key, bytes.fromhex(version), bytes.fromhex(digest)))

    def check_rejection(self, key, version, error):
        function = self.test.functions.registerTest(key, version, bytes([1]) * 32)
        selector = self.web3.to_hex(self.web3.keccak(text=f"{error}()")[:4])
        try:
            function.call({"from": self.evaluator})
        except ContractLogicError as exc:
            if str(exc.data).lower() == selector.lower():
                return {"expected_revert": error, "error_selector": selector}
            raise
        raise ValueError(f"Contract unexpectedly accepted a request expected to revert with {error}")
