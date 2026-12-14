// SPDX-License-Identifier: MIT
pragma solidity 0.8.28;

contract SelectionRegistry {
    error Unauthorized();
    error InvalidSelection();
    error SelectionExists();

    struct Selection {
        bytes32 experimentId;
        bytes32 sensorId;
        bytes32 ruleVersion;
        bytes32 modelVersion;
        bytes32 reportHash;
        address evaluator;
    }

    address public immutable evaluator;
    mapping(bytes32 => Selection) public selections;

    event SelectionRegistered(bytes32 indexed key, bytes32 indexed experimentId, bytes32 indexed sensorId);

    constructor() {
        evaluator = msg.sender;
    }

    function selectionKey(bytes32 experimentId, bytes32 sensorId) public pure returns (bytes32) {
        return keccak256(abi.encode(experimentId, sensorId));
    }

    function registerSelection(
        bytes32 experimentId, bytes32 sensorId, bytes32 ruleVersion, bytes32 modelVersion, bytes32 reportHash
    ) external returns (bytes32 key) {
        if (msg.sender != evaluator) revert Unauthorized();
        if (
            experimentId == bytes32(0) || sensorId == bytes32(0) || ruleVersion == bytes32(0)
                || modelVersion == bytes32(0) || reportHash == bytes32(0)
        ) {
            revert InvalidSelection();
        }
        key = selectionKey(experimentId, sensorId);
        if (selections[key].evaluator != address(0)) revert SelectionExists();
        selections[key] = Selection(experimentId, sensorId, ruleVersion, modelVersion, reportHash, msg.sender);
        emit SelectionRegistered(key, experimentId, sensorId);
    }

    function selectedVersion(bytes32 key) external view returns (bytes32) {
        return selections[key].modelVersion;
    }
}
