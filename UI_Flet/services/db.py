import sys
import os
import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from mysql.dataDB import selectDB, insertDB, updateDB, get_attendance_time


# ==================== 用户认证 ====================

def verify_user(username, password):
    sql = "SELECT * FROM user WHERE username = %s AND password = %s"
    result = selectDB(sql, (username, password))
    if result and len(result) > 0:
        user = result[0]
        if user.get('is_admin', 0) != 1:
            return None
        return user
    return None


# ==================== 仪表盘统计 ====================

def _admin_filter(admin_username):
    """总管理员(admin)看全部，部门管理员只看自己部门"""
    if admin_username and admin_username != 'admin':
        return "AND admin_username = %s", (admin_username,)
    return "", ()


def get_dashboard_stats(admin_username=None):
    today = datetime.date.today().strftime('%Y-%m-%d')
    filter_sql, filter_params = _admin_filter(admin_username)

    result = selectDB(
        f"SELECT COUNT(*) as cnt FROM attendance_records WHERE DATE(clock_time) = %s {filter_sql}",
        (today,) + filter_params,
    )
    today_attendance = result[0]['cnt'] if result else 0

    result = selectDB(
        f"SELECT COUNT(*) as cnt FROM attendance_records WHERE DATE(clock_time) = %s AND status = 1 {filter_sql}",
        (today,) + filter_params,
    )
    punch_success = result[0]['cnt'] if result else 0

    result = selectDB(
        f"SELECT COUNT(*) as cnt FROM attendance_records WHERE DATE(clock_time) = %s AND status = 2 {filter_sql}",
        (today,) + filter_params,
    )
    late_count = result[0]['cnt'] if result else 0

    miss_count = max(today_attendance - punch_success - late_count, 0)

    return {
        "today_attendance": today_attendance,
        "punch_success": punch_success,
        "late_count": late_count,
        "miss_count": miss_count,
    }


# ==================== 考勤记录 ====================

def get_attendance_records(page=1, page_size=20, admin_username=None, date_from=None, date_to=None):
    offset = (page - 1) * page_size
    filter_sql, filter_params = _admin_filter(admin_username)
    if date_from:
        filter_sql += " AND DATE(clock_time) >= %s"
        filter_params += (date_from,)
    if date_to:
        filter_sql += " AND DATE(clock_time) <= %s"
        filter_params += (date_to,)
    sql = (
        f"SELECT id, uid, real_name, clock_time, status, remark, department, admin_username "
        f"FROM attendance_records WHERE 1=1 {filter_sql} ORDER BY clock_time DESC LIMIT %s OFFSET %s"
    )
    records = selectDB(sql, filter_params + (page_size, offset))
    return records if records else []


def get_attendance_count(admin_username=None, date_from=None, date_to=None):
    filter_sql, filter_params = _admin_filter(admin_username)
    if date_from:
        filter_sql += " AND DATE(clock_time) >= %s"
        filter_params += (date_from,)
    if date_to:
        filter_sql += " AND DATE(clock_time) <= %s"
        filter_params += (date_to,)
    result = selectDB(f"SELECT COUNT(*) as cnt FROM attendance_records WHERE 1=1 {filter_sql}", filter_params)
    if result and len(result) > 0:
        return result[0]['cnt']
    return 0


def get_all_attendance(admin_username=None):
    filter_sql, filter_params = _admin_filter(admin_username)
    sql = (
        f"SELECT id, uid, real_name, clock_time, status, remark, department, admin_username "
        f"FROM attendance_records WHERE 1=1 {filter_sql} ORDER BY clock_time DESC"
    )
    return selectDB(sql, filter_params) or []


def insert_attendance_record(uid, real_name, status, department="", admin_username="", face_image_path="", remark="", clock_time=None):
    if clock_time is None:
        clock_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    sql = (
        "INSERT INTO attendance_records "
        "(uid, real_name, clock_time, face_image_path, status, remark, department, admin_username) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
    )
    result = insertDB(sql, (uid, real_name, clock_time, face_image_path, status, remark, department, admin_username))
    return result is not None


def update_attendance_record(record_id, status=None, clock_time=None, remark=None, real_name=None, department=None):
    fields = []
    params = []
    if status is not None:
        fields.append("status = %s"); params.append(status)
    if clock_time is not None:
        fields.append("clock_time = %s"); params.append(clock_time)
    if remark is not None:
        fields.append("remark = %s"); params.append(remark)
    if real_name is not None:
        fields.append("real_name = %s"); params.append(real_name)
    if department is not None:
        fields.append("department = %s"); params.append(department)
    if not fields: return False
    params.append(record_id)
    sql = f"UPDATE attendance_records SET {', '.join(fields)} WHERE id = %s"
    result = updateDB(sql, tuple(params))
    return result is not None


def delete_attendance_record(record_id):
    result = updateDB("DELETE FROM attendance_records WHERE id = %s", (record_id,))
    return result is not None


def search_employees(keyword):
    sql = "SELECT uid, real_name, department FROM employees WHERE real_name LIKE %s ORDER BY real_name LIMIT 20"
    result = selectDB(sql, (f"%{keyword}%",))
    return result or []


# ==================== 考勤设置 ====================

def get_attendance_time_from_db():
    result = get_attendance_time()
    if result:
        start = str(result.get('start_time', ''))
        end = str(result.get('end_time', ''))
        if ' ' in start:
            start = start.split(' ')[1][:5]
        if ' ' in end:
            end = end.split(' ')[1][:5]
        return {"start_time": start or "09:00", "end_time": end or "18:00"}
    return {"start_time": "09:00", "end_time": "18:00"}


def save_attendance_time(start_time, end_time):
    # 校验时间格式（不支持 24:00，改为 23:59）
    for t in (start_time, end_time):
        try:
            h, m = t.split(':')
            h_int = int(h); m_int = int(m)
            if h_int > 23: h = '23'
            if m_int > 59: m = '59'
        except Exception:
            return False
    # attendance_settings 的 start_time/end_time 是 datetime 类型，需要完整日期时间
    now_date = datetime.date.today().strftime('%Y-%m-%d')
    start_dt = f"{now_date} {start_time}:00"
    end_dt = f"{now_date} {end_time}:00"
    existing = selectDB("SELECT id FROM attendance_settings LIMIT 1")
    if existing and len(existing) > 0:
        sql = "UPDATE attendance_settings SET start_time = %s, end_time = %s WHERE id = %s"
        result = updateDB(sql, (start_dt, end_dt, existing[0]['id']))
    else:
        sql = "INSERT INTO attendance_settings (start_time, end_time) VALUES (%s, %s)"
        result = insertDB(sql, (start_dt, end_dt))
    return result is not None


# ==================== 用户管理（管理员） ====================

def get_all_users():
    sql = "SELECT id, username, nick_name, register_time, is_admin, department FROM user ORDER BY id"
    return selectDB(sql) or []


def insert_user(username, password, nick_name, is_admin=0):
    sql = (
        "INSERT INTO user (username, password, nick_name, is_admin, register_time) "
        "VALUES (%s, %s, %s, %s, NOW())"
    )
    result = insertDB(sql, (username, password, nick_name, is_admin))
    return result is not None


def delete_user(user_id):
    result = updateDB("DELETE FROM user WHERE id = %s", (user_id,))
    return result is not None


def get_all_admin_users():
    """获取所有管理员用户（含部门和状态）"""
    sql = "SELECT id, username, nick_name, is_admin, department, status, register_time FROM user ORDER BY id"
    return selectDB(sql) or []


def update_user_admin(user_id, department=None, status=None):
    """更新管理员的部门和状态"""
    fields = []; params = []
    if department is not None:
        fields.append("department = %s"); params.append(department)
    if status is not None:
        fields.append("status = %s"); params.append(status)
    if not fields: return False
    params.append(user_id)
    sql = f"UPDATE user SET {', '.join(fields)} WHERE id = %s"
    result = updateDB(sql, tuple(params))
    return result is not None


# ==================== 员工管理 ====================

def get_all_employees():
    sql = "SELECT id, uid, nick_name, username, real_name, department, admin_username FROM employees ORDER BY id"
    return selectDB(sql) or []


def delete_employee(emp_id):
    """删除员工及其人脸数据（级联删除 employee_faces）"""
    emp = selectDB("SELECT uid FROM employees WHERE id = %s", (emp_id,))
    uid = emp[0]['uid'] if emp else None
    if uid:
        updateDB("DELETE FROM employee_faces WHERE uid = %s", (uid,))
    result = updateDB("DELETE FROM employees WHERE id = %s", (emp_id,))
    return result is not None


def get_next_uid():
    result = selectDB("SELECT COALESCE(MAX(CAST(uid AS UNSIGNED)), 0) + 1 as next_uid FROM employees")
    if result:
        return str(result[0]['next_uid'])
    return "1"


# ==================== 用户管理 CRUD ====================

def update_user(user_id, username=None, password=None, nick_name=None, is_admin=None):
    fields = []
    params = []
    if username is not None:
        fields.append("username = %s")
        params.append(username)
    if password is not None:
        fields.append("password = %s")
        params.append(password)
    if nick_name is not None:
        fields.append("nick_name = %s")
        params.append(nick_name)
    if is_admin is not None:
        fields.append("is_admin = %s")
        params.append(is_admin)
    if not fields:
        return False
    params.append(user_id)
    sql = f"UPDATE user SET {', '.join(fields)} WHERE id = %s"
    result = updateDB(sql, tuple(params))
    return result is not None


# ==================== 员工管理 CRUD（含部门字段） ====================

def insert_employee(uid, nick_name, username, real_name, department="", admin_username=""):
    sql = (
        "INSERT INTO employees (uid, nick_name, username, real_name, department, admin_username) "
        "VALUES (%s, %s, %s, %s, %s, %s)"
    )
    result = insertDB(sql, (uid, nick_name, username, real_name, department, admin_username))
    return result is not None


def update_employee(emp_id, uid=None, nick_name=None, username=None, real_name=None, department=None, admin_username=None):
    fields = []
    params = []
    if uid is not None:
        fields.append("uid = %s")
        params.append(uid)
    if nick_name is not None:
        fields.append("nick_name = %s")
        params.append(nick_name)
    if username is not None:
        fields.append("username = %s")
        params.append(username)
    if real_name is not None:
        fields.append("real_name = %s")
        params.append(real_name)
    if department is not None:
        fields.append("department = %s")
        params.append(department)
    if admin_username is not None:
        fields.append("admin_username = %s")
        params.append(admin_username)
    if not fields:
        return False
    params.append(emp_id)
    sql = f"UPDATE employees SET {', '.join(fields)} WHERE id = %s"
    result = updateDB(sql, tuple(params))
    return result is not None


def get_departments():
    """从 departments 表获取部门列表"""
    result = selectDB("SELECT department_name FROM departments ORDER BY department_name")
    return [r['department_name'] for r in result] if result else []


def add_department(name):
    """新建部门"""
    result = insertDB("INSERT IGNORE INTO departments (department_name) VALUES (%s)", (name,))
    return result is not None


def rename_department(old_name, new_name):
    """重命名部门并同步所有关联数据"""
    if old_name == new_name: return True
    # 检查新名称是否冲突
    exist = selectDB("SELECT id FROM departments WHERE department_name = %s", (new_name,))
    if exist: return False
    # 更新主表
    updateDB("UPDATE departments SET department_name = %s WHERE department_name = %s", (new_name, old_name))
    # 同步关联表
    for table in ['user', 'employees', 'attendance_records']:
        updateDB(f"UPDATE {table} SET department = %s WHERE department = %s", (new_name, old_name))
    return True


def delete_department(name):
    """删除部门（仅当无关联数据时）"""
    for table in ['user', 'employees', 'attendance_records']:
        result = selectDB(
            f"SELECT COUNT(*) as cnt FROM {table} WHERE department = %s", (name,)
        )
        if result and result[0]['cnt'] > 0:
            return False, f"该部门在{table}中仍有{result[0]['cnt']}条关联数据，无法删除"
    updateDB("DELETE FROM departments WHERE department_name = %s", (name,))
    return True, "删除成功"


def get_departments_with_stats():
    """获取部门列表（含人数统计）"""
    depts = selectDB("SELECT * FROM departments ORDER BY department_name")
    result = []
    for d in depts:
        name = d['department_name']
        admins = selectDB("SELECT COUNT(*) as cnt FROM user WHERE department = %s", (name,))
        emps = selectDB("SELECT COUNT(*) as cnt FROM employees WHERE department = %s", (name,))
        atts = selectDB("SELECT COUNT(*) as cnt FROM attendance_records WHERE department = %s", (name,))
        result.append({
            'id': d['id'], 'department_name': name,
            'created_at': str(d.get('created_at', ''))[:19],
            'admin_count': admins[0]['cnt'] if admins else 0,
            'employee_count': emps[0]['cnt'] if emps else 0,
            'attendance_count': atts[0]['cnt'] if atts else 0,
        })
    return result


# ==================== 考勤记录筛选 ====================

def get_filtered_attendance(date_from=None, date_to=None, department=None, uid=None, admin_username=None):
    conditions = []
    params = []
    if date_from:
        conditions.append("a.clock_time >= %s")
        params.append(date_from)
    if date_to:
        conditions.append("a.clock_time <= %s")
        params.append(date_to + " 23:59:59")
    if department:
        conditions.append("a.department = %s")
        params.append(department)
    if uid:
        conditions.append("a.uid = %s")
        params.append(uid)
    # 部门管理员隔离
    if admin_username and admin_username != 'admin':
        conditions.append("a.admin_username = %s")
        params.append(admin_username)
    where = " AND ".join(conditions) if conditions else "1=1"
    sql = (
        f"SELECT a.id, a.uid, a.real_name, a.clock_time, a.status, a.remark, a.department, a.admin_username "
        f"FROM attendance_records a "
        f"WHERE {where} ORDER BY a.clock_time DESC"
    )
    return selectDB(sql, tuple(params)) if params else selectDB(sql)


# ==================== 人脸特征操作 ====================

def insert_face_embedding(uid, mirror, mask, face_embedding):
    sql = (
        "INSERT INTO employee_faces (uid, mirror, mask, face_embedding) "
        "VALUES (%s, %s, %s, %s)"
    )
    result = insertDB(sql, (uid, mirror, mask, str(face_embedding)))
    return result is not None


def get_employee_by_username(username):
    sql = "SELECT * FROM employees WHERE username = %s LIMIT 1"
    result = selectDB(sql, (username,))
    return result[0] if result else None


def get_employee_by_uid(uid):
    sql = "SELECT * FROM employees WHERE uid = %s LIMIT 1"
    result = selectDB(sql, (uid,))
    return result[0] if result else None


def check_today_punched(uid):
    today = datetime.date.today().strftime('%Y-%m-%d')
    sql = (
        "SELECT COUNT(*) as cnt FROM attendance_records "
        "WHERE uid = %s AND DATE(clock_time) = %s"
    )
    result = selectDB(sql, (uid, today))
    if result and result[0]['cnt'] > 0:
        return True
    return False


# ==================== CSV 导出 ====================

STATUS_MAP = {1: '正常', 2: '迟到', 3: '早退', 4: '缺勤', 5: '请假'}


def _status_name(status):
    return STATUS_MAP.get(status, '异常')


def export_attendance_csv(filepath, admin_username=None, date_from=None, date_to=None, department=None, status=None):
    import csv
    conditions = []
    params = []

    # 部门管理员隔离
    if admin_username and admin_username != 'admin':
        conditions.append("a.admin_username = %s")
        params.append(admin_username)

    if date_from:
        conditions.append("DATE(a.clock_time) >= %s")
        params.append(date_from)
    if date_to:
        conditions.append("DATE(a.clock_time) <= %s")
        params.append(date_to)
    if department:
        conditions.append("a.department = %s")
        params.append(department)
    if status is not None:
        conditions.append("a.status = %s")
        params.append(status)

    where = " AND ".join(conditions) if conditions else "1=1"
    sql = (
        f"SELECT a.real_name, DATE(a.clock_time) as punch_date, "
        f"TIME(a.clock_time) as punch_time, a.department, a.admin_username, "
        f"a.status, a.remark "
        f"FROM attendance_records a WHERE {where} ORDER BY a.clock_time DESC"
    )
    records = selectDB(sql, tuple(params)) if params else selectDB(sql)

    with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['姓名', '部门', '打卡日期', '打卡时间', '考勤状态', '管理员账号', '备注'])
        for r in records:
            writer.writerow([
                r.get('real_name', ''),
                r.get('department', ''),
                str(r.get('punch_date', '')),
                str(r.get('punch_time', '')),
                _status_name(r.get('status', 1)),
                r.get('admin_username', ''),
                r.get('remark', ''),
            ])
    return filepath


def get_all_face_features():
    """加载所有人脸特征，返回 (features列表, uids列表, names列表)"""
    import json
    features = []
    uids = []
    names = []
    try:
        sql = (
            "SELECT ef.uid, ef.face_embedding, e.real_name "
            "FROM employee_faces ef LEFT JOIN employees e ON ef.uid = e.uid"
        )
        result = selectDB(sql)
        for row in result:
            embedding_str = row.get('face_embedding')
            if embedding_str:
                try:
                    fea = json.loads(embedding_str)
                except Exception:
                    try:
                        fea = eval(embedding_str)
                    except Exception:
                        continue
                features.append(fea)
                uids.append(row.get('uid', ''))
                names.append(row.get('real_name', row.get('uid', '')))
    except Exception as e:
        print(f"get_all_face_features error: {e}")
    return features, uids, names
