// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

import {SelectionRegistry} from "./SelectionRegistry.sol";

contract TestRegistry {
    error Unauthorized();
    error SelectionRequired();
    error VersionMismatch();
    error TestExists();
    error InvalidReport();

    struct TestRecord {
        bytes32 modelVersion;
        bytes32 reportHash;
        address evaluator;
    }

    SelectionRegistry public immutable selectionRegistry;
    address public immutable evaluator;
    mapping(bytes32 => TestRecord) public tests;

    event TestRegistered(bytes32 indexed key, bytes32 indexed modelVersion);

    constructor(SelectionRegistry registry) {
        selectionRegistry = registry;
        evaluator = registry.evaluator();
    }

    function registerTest(bytes32 key, bytes32 modelVersion, bytes32 reportHash) external {
        if (msg.sender != evaluator) revert Unauthorized();
        bytes32 selected = selectionRegistry.selectedVersion(key);
        if (selected == bytes32(0)) revert SelectionRequired();
        if (selected != modelVersion) revert VersionMismatch();
        if (tests[key].evaluator != address(0)) revert TestExists();
        if (reportHash == bytes32(0)) revert InvalidReport();
        tests[key] = TestRecord(modelVersion, reportHash, msg.sender);
        emit TestRegistered(key, modelVersion);
    }
}
