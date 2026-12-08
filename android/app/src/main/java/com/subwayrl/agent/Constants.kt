package com.subwayrl.agent

/** PC tarafındaki pc/subway_rl/constants.py ile BİREBİR aynı olmalı. */
object C {
    const val OBS_W = 96
    const val OBS_H = 160
    const val OBS_C = 3
    const val FRAME_BYTES = OBS_W * OBS_H * OBS_C
    const val STACK = 4
    const val HIST = 8
    const val CONTROL_HZ = 20
    const val PORT = 7777
    const val PROTOCOL_VERSION = 1

    val ACTIONS = arrayOf("NOOP", "LEFT", "RIGHT", "UP", "DOWN", "HOVER")
    const val N_ACTIONS = 6
    const val NOOP = 0
    const val LEFT = 1
    const val RIGHT = 2
    const val UP = 3
    const val DOWN = 4
    const val HOVER = 5

    val STATES = arrayOf("PLAYING", "SAVE_ME", "GAME_OVER", "MENU", "OTHER")
    const val PLAYING = 0

    // Protokol mesaj tipleri
    const val MSG_INFO = 'I'.code
    const val MSG_FRAME = 'F'.code
    const val MSG_LOG = 'L'.code
    const val MSG_ACK = 'K'.code
    const val MSG_ACTION = 'A'.code
    const val MSG_TAP = 'T'.code
    const val MSG_CONFIG = 'C'.code
    const val MSG_MODEL = 'M'.code
    const val MSG_PING = 'P'.code
}
