"""Recovered Java syntax facts for teacher review, without compilation or execution."""
import re

def structure_facts(code):
    try:
        from tree_sitter import Language,Parser
        import tree_sitter_java
    except ImportError:
        return {'available':False,'scope':'Optional local Java parser is not installed.'}
    # Part labels are not Java. Preserve line numbering while removing only those labels.
    source=re.sub(r'(?m)^[ \t]*Part[ \t]*\([a-z]\)[ \t]*$',lambda m:'// '+m.group(),code)
    parser=Parser(Language(tree_sitter_java.language()))
    initial=parser.parse(source.encode())
    wrapped=not any(n.type in ('class_declaration','interface_declaration','enum_declaration','record_declaration') for n in initial.root_node.named_children)
    if wrapped:source='class __ScoringWrapper {\n'+source+'\n}'
    data=source.encode();tree=parser.parse(data)
    declarations=[];methods=[];conditions=[]
    def text(node):return data[node.start_byte:node.end_byte].decode(errors='replace') if node else None
    def owner(node):
        parent=node.parent
        while parent:
            if parent.type in ('method_declaration','constructor_declaration'):
                return {'kind':parent.type,'name':text(parent.child_by_field_name('name'))}
            parent=parent.parent
        return None
    def walk(node):
        if node.type in ('field_declaration','local_variable_declaration'):
            context=owner(node);kind=node.type
            if wrapped and kind=='field_declaration' and context is None:kind='fragment_declaration_scope_unknown'
            for decl in node.named_children:
                if decl.type!='variable_declarator':continue
                declarations.append({'kind':kind,'name':text(decl.child_by_field_name('name')),'type':text(node.child_by_field_name('type')),'owner':context,'line':node.start_point[0]+1-int(wrapped),'snippet':text(node)[:220]})
        if node.type in ('method_declaration','constructor_declaration'):
            body=node.child_by_field_name('body')
            header=data[node.start_byte:(body.start_byte if body else node.end_byte)].decode(errors='replace')
            methods.append({'kind':node.type,'name':text(node.child_by_field_name('name')),'return_type':text(node.child_by_field_name('type')),'header':header[:260]})
        if node.type in ('if_statement','while_statement','for_statement'):
            condition=node.child_by_field_name('condition')
            if condition:conditions.append(text(condition)[:200])
        for child in node.named_children:walk(child)
    walk(tree.root_node)
    return {'available':True,'parse_errors_present':tree.root_node.has_error,'scope':'Recovered syntax only. Parse errors do not imply zero credit. Fragment declaration scope can be unknown. No code executes.','declarations':declarations[:25],'methods':methods[:12],'conditions':conditions[:20]}
