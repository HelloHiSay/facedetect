import pymysql
import threading
import time

_config = {
    'host': 'localhost',
    'user': 'root',
    'password': 'dwadr9213',
    'database': 'ty_face',
    'autocommit': True,
}

_lock = threading.Lock()
_conn = None
_cur = None


def _new_connection():
    c = pymysql.connect(**_config)
    return c, c.cursor(pymysql.cursors.DictCursor)


def _get_cursor():
    global _conn, _cur
    with _lock:
        # 首次连接
        if _conn is None:
            _conn, _cur = _new_connection()
            return _cur, _conn

        # 检查现有连接是否有效
        try:
            _conn.ping(reconnect=True)
            _cur = _conn.cursor(pymysql.cursors.DictCursor)
        except Exception:
            try:
                _conn.close()
            except Exception:
                pass
            _conn, _cur = _new_connection()

        return _cur, _conn


def _execute(op, sql, params=None):
    """统一执行入口，线程安全，自动重试"""
    with _lock:
        for attempt in range(2):
            try:
                cur, conn = _get_cursor_locked()
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                if op in ('insert', 'update', 'delete'):
                    conn.commit()
                if op == 'select':
                    return cur.fetchall()
                return cur.rowcount
            except (pymysql.Error, OSError, AttributeError, ValueError) as e:
                if attempt == 0:
                    # 强制重连
                    global _conn, _cur
                    try: _conn.close()
                    except: pass
                    _conn = None; _cur = None
                    time.sleep(0.1)
                    continue
                print(f"DB {op} Error: {e}")
                if op == 'select':
                    return []
                return None


def _get_cursor_locked():
    """在持有锁的情况下获取游标（内部用）"""
    global _conn, _cur
    try:
        _conn.ping(reconnect=True)
        _cur = _conn.cursor(pymysql.cursors.DictCursor)
    except Exception:
        try: _conn.close()
        except: pass
        _conn, _cur = _new_connection()
    return _cur, _conn


def selectDB(sql, params=None):
    return _execute('select', sql, params)


def insertDB(sql, params=None):
    return _execute('insert', sql, params)


def updateDB(sql, params=None):
    return _execute('update', sql, params)


def delDB(sql_list):
    for sql in sql_list:
        _execute('delete', sql)
    return "success"


def get_attendance_time():
    result = selectDB("SELECT start_time, end_time FROM attendance_settings ORDER BY id DESC LIMIT 1")
    if result:
        return result[0]
    return None


def closeDB():
    global _conn
    with _lock:
        if _conn:
            try: _conn.close()
            except: pass
            _conn = None


class AppContext:
    USER = None
    mainWin = None
    loginWin = None
    Ui_registerWindow = None
    projectPath = None
    AIWindow = None
